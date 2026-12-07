"""Estimate incremental information on unseen recording dates, without refitting the encoder."""

import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .closed_loop_report import paired
from .cross_wave_data import DOC


def diagnose():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    with np.load(DOC / "observations.npz") as obs:
        anc_counts = obs["counts"]
    pred = np.load(DOC / "forecasts.npz")
    out = np.load(DOC / "outcomes.npz")
    nets = (
        "diffusion",
        "point-residual",
        "mdn",
        "flow",
        "window-event",
        "swapped-cell",
    )
    xs = {}
    ys = []
    dates = []
    ids = []
    for i, c in enumerate(cells):
        nid = c["cell"]
        mask = np.array([r["family"] == "APWaveform" for r in c["targets"]])
        amp = np.array([r["amp"] for r in c["targets"]])[mask]
        x = np.column_stack((np.log(amp), np.log(amp / c["anchors"][0]["amp"])))

        def add(k, z):
            xs.setdefault(k, []).append(z)

        add("current", x)
        # Same training budget for current-only, calibrated models and models augmented with current.
        add(
            "current+long-counts",
            np.column_stack(
                (x, np.tile(np.log1p(anc_counts[i, :, [0, 2]]).ravel(), (len(x), 1)))
            ),
        )
        for k in nets:
            p = pred[k + "/" + nid][mask]
            l = logit(np.clip(p, 0.5 / 65, 1 - 0.5 / 65))[:, None]
            add(k, l)
            add("current+" + k, np.column_stack((x, l)))
        ys.extend(out[nid][mask] > 0)
        dates.extend([c["date"]] * len(x))
        ids.extend([i] * len(x))
    y = np.asarray(ys, dtype=int)
    days = np.asarray(dates)
    ids = np.asarray(ids)
    wt = 1 / np.bincount(ids)[ids]
    result = {}
    probs = {}
    for k, zs in xs.items():
        z = np.concatenate(zs)
        p = np.empty(len(y))
        for day in np.unique(days):
            tr = days != day
            te = ~tr
            w = wt[tr] / wt[tr].mean()
            if len(np.unique(y[tr])) == 1:
                p[te] = (w @ y[tr] + 0.5) / (w.sum() + 1)
                continue
            sc = StandardScaler().fit(z[tr], sample_weight=w)
            net = LogisticRegression(C=1, solver="lbfgs", max_iter=500).fit(
                sc.transform(z[tr]), y[tr], sample_weight=w
            )
            p[te] = net.predict_proba(sc.transform(z[te]))[:, 1]
        loss = (p - y) ** 2
        by = np.bincount(ids, weights=loss) / np.bincount(ids)
        probs[k] = p
        result[k] = {"brier": float(by.mean()), "per_cell": by.tolist()}
    for k, v in result.items():
        d = np.array(v["per_cell"]) - np.array(result["current"]["per_cell"])
        v["minus_current_by_date"] = paired(d, [c["date"] for c in cells])
    np.savez_compressed(
        DOC / "calibrated-predictions.npz", truth=y, cell_index=ids, **probs
    )
    (DOC / "calibration.json").write_text(json.dumps(result, indent=1) + "\n")
    print([(k, round(v["brier"], 4)) for k, v in result.items()])


if __name__ == "__main__":
    diagnose()
