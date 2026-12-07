"""Time-resolved forecasts and a separate extraction of first-spike times."""

import argparse
import json

import numpy as np
import torch
from numba import njit, prange, set_num_threads

from .active_data import parameters
from .closed_loop_report import paired
from .cross_wave_data import BOUNDS, DOC, SHORT, voltage
from .cross_wave_predict import parameter_banks
from .response_transfer import DT, first_spike


def crossing(v, on, end, dt, threshold=-10):
    rising = np.flatnonzero(
        (v[on - 1 : end - 1] < threshold) & (v[on:end] >= threshold)
    )
    return rising[0] * dt if len(rising) else np.inf


@njit(cache=True, parallel=True)
def times(bank, amps, durations):
    out = np.empty((len(amps), len(bank)))
    for j in prange(len(amps)):
        for i in range(len(bank)):
            out[j, i] = first_spike(bank[i], amps[j], durations[j], 4.0 - DT)
    return out


@torch.inference_mode()
def predict():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    with np.load(DOC / "observations.npz") as obs:
        vv = obs["voltage"]
    banks = parameter_banks(vv)
    results = {}
    previous = np.load(DOC / "forecasts.npz")
    for i, c in enumerate(cells):
        amps = np.array([r["amp"] for r in c["targets"]])
        widths = np.array(
            [BOUNDS[r["family"]][1] - BOUNDS[r["family"]][0] for r in c["targets"]]
        )
        anc = np.array([r["amp"] for r in c["anchors"]])
        order = anc.argsort()
        for k, u in banks.items():
            pars = parameters(u[i].astype(float))
            pars[:, 4] *= anc[0] / 360
            key = k + "/" + c["cell"]
            all_t = times(pars, amps, widths)
            np.testing.assert_array_equal(np.isfinite(all_t).mean(1), previous[key])
            results[key] = all_t
        anchors = np.array([crossing(v, 200, 2120, 0.25) for v in vv[i]])[order]
        # Weights reproduce empirical interpolation exactly, without finite Monte Carlo noise.
        weights = np.column_stack([np.interp(amps, anc[order], v) for v in np.eye(3)])
        results["observed-times/" + c["cell"]] = np.broadcast_to(
            anchors, (len(amps), 3)
        )
        results["weights/" + c["cell"]] = weights
    np.savez_compressed(DOC / "time-forecasts.npz", **results)


def score():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    forecast = np.load(DOC / "time-forecasts.npz")
    terminal = np.load(DOC / "forecasts.npz")
    original = np.load(DOC / "outcomes.npz")
    names = sorted(
        {k.split("/")[0] for k in forecast.files if not k.startswith("weights/")}
    )
    observed = {}
    all_scores = {}
    sensitivity = {}
    for c in cells:
        ys = []
        for r in c["targets"]:
            start, end = BOUNDS[r["family"]]
            dt = r["dt"] * 1000
            v = voltage(r, c["ljp"])
            ys.append(
                [
                    crossing(v, round(start / dt), round((end + 4) / dt), dt, t)
                    for t in (-20, -10, 0)
                ]
            )
        yt = np.array(ys)
        nid = c["cell"]
        observed[nid] = yt
        np.testing.assert_array_equal(np.isfinite(yt[:, 1]), original[nid] > 0)
        for fam in SHORT:
            ix = np.array([r["family"] == fam for r in c["targets"]])
            if not ix.any():
                continue
            y = yt[ix, 1]
            stop = BOUNDS[fam][1] - BOUNDS[fam][0] + 4
            grid = np.arange(0, stop, 0.25)
            for k in names:
                ts = forecast[k + "/" + nid][ix]
                if k == "observed-times":
                    w = forecast["weights/" + nid][ix]
                    s = np.argsort(ts, axis=1)
                    cdf = ((ts[:, :, None] <= grid) * w[:, :, None]).sum(1)
                    csum = np.take_along_axis(w, s, axis=1).cumsum(1)
                    idx = (csum >= 0.5).argmax(1)
                    median = np.take_along_axis(ts, s, axis=1)[
                        np.arange(len(ts)), idx
                    ].clip(max=stop)
                else:
                    cdf = (ts[:, :, None] <= grid).mean(1)
                    median = np.median(ts.clip(max=stop), axis=1)
                truth = y[:, None] <= grid
                loss = float(((cdf - truth) ** 2).mean())
                err = float(abs(median - y.clip(max=stop)).mean())
                all_scores.setdefault(fam, {}).setdefault(k, []).append((loss, err))
            for k in (
                "diffusion",
                "flow",
                "point-residual",
                "prior",
                "swapped-cell",
                "window-event",
            ):
                p = terminal[k + "/" + nid][ix]
                sensitivity.setdefault(fam, {}).setdefault(k, []).append(
                    ((p[:, None] - np.isfinite(yt[ix])) ** 2).mean(0)
                )
    report = {}
    for f, metrics in all_scores.items():
        report[f] = {}
        dates = [
            c["date"] for c in cells if any(r["family"] == f for r in c["targets"])
        ]
        for name, rows in metrics.items():
            v = np.array(rows)
            delta = np.array(metrics["diffusion"])[:, 0] - v[:, 0]
            report[f][name] = {
                "integrated_brier": float(v[:, 0].mean()),
                "capped_time_mae_ms": float(v[:, 1].mean()),
                "diff_minus_date": paired(delta, dates),
                "per_cell": rows,
            }
    np.savez_compressed(DOC / "time-outcomes.npz", **observed)
    (DOC / "time-scores.json").write_text(
        json.dumps(
            {
                "methods": report,
                "threshold_sensitivity": {
                    f: {k: np.mean(v, axis=0).tolist() for k, v in z.items()}
                    for f, z in sensitivity.items()
                },
            },
            indent=1,
        )
        + "\n"
    )
    for f, table in report.items():
        print(
            f,
            [
                (k, round(m["integrated_brier"], 3), round(m["capped_time_mae_ms"], 2))
                for k, m in table.items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "score"))
    a = p.parse_args()
    torch.set_num_threads(1)
    set_num_threads(3)
    if a.stage == "predict":
        predict()
    else:
        score()
