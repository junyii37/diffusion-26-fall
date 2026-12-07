"""Check whether three observed spike latencies calibrate cross-duration excitability."""

import json

import numpy as np
import torch
from numba import set_num_threads

from .active_data import parameters
from .closed_loop_report import paired
from .cross_wave_data import BOUNDS, DOC, SHORT
from .cross_wave_predict import parameter_banks
from .cross_wave_time import crossing, times


@torch.inference_mode()
def diagnose():
    cs = json.loads((DOC / "design.json").read_text())["cells"]
    ticks = np.arange(0, 54, 0.25)
    gains = np.array(
        sorted(
            [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0],
            key=lambda x: abs(np.log(x)),
        )
    )
    with np.load(DOC / "observations.npz") as obs:
        vv = obs["voltage"]
    banks = parameter_banks(vv)
    estimates = {}
    gt = {}
    probs = {}
    for i, c in enumerate(cs):
        anc = np.array([r["amp"] for r in c["anchors"]])
        ys = np.array([crossing(v, 200, 2120, 0.25) for v in vv[i]])
        amp = np.array([r["amp"] for r in c["targets"]])
        w = np.array(
            [BOUNDS[r["family"]][1] - BOUNDS[r["family"]][0] for r in c["targets"]]
        )
        for name, unit in banks.items():
            pars = parameters(unit[i].astype(float))
            pars[:, 4] *= anc[0] / 360.0
            # Use a 54 ms square and only score times before it ends.
            ts = times(
                pars, np.outer(gains, anc).ravel(), np.full(3 * len(gains), 54.0)
            ).reshape(len(gains), 3, -1)
            cdf = (ts[:, :, :, None] <= ticks).mean(2)
            val = ((cdf - (ys[:, None] <= ticks)) ** 2).mean((1, 2))
            g = gains[val.argmin()]
            key = name + "/" + c["cell"]
            estimates[key] = float(g)
            gt[key] = times(pars, g * amp, w)
            probs[key] = np.isfinite(gt[key]).mean(1)
    np.savez_compressed(DOC / "gain-forecasts.npz", **gt)
    (DOC / "gains.json").write_text(json.dumps(estimates, indent=1) + "\n")
    # Held observations are opened only after every gain and forecast is fixed.
    truth = np.load(DOC / "time-outcomes.npz")
    frozen = json.loads((DOC / "time-scores.json").read_text())["methods"]
    earlier = json.loads((DOC / "scores.json").read_text())["families"]
    table = {}
    for fam in SHORT:
        table[fam] = {}
        for name in banks:
            a = []
            days = []
            for c in cs:
                idx = np.array([r["family"] == fam for r in c["targets"]])
                if not idx.any():
                    continue
                key = name + "/" + c["cell"]
                t = gt[key][idx]
                y = truth[c["cell"]][idx, 1]
                stop = BOUNDS[fam][1] - BOUNDS[fam][0] + 4
                grid = np.arange(0, stop, 0.25)
                ib = float(
                    (
                        ((t[:, :, None] <= grid).mean(1) - (y[:, None] <= grid)) ** 2
                    ).mean()
                )
                a.append(
                    [
                        float(((probs[key][idx] - np.isfinite(y)) ** 2).mean()),
                        ib,
                        float(
                            abs(
                                np.median(t.clip(max=stop), axis=1) - y.clip(max=stop)
                            ).mean()
                        ),
                    ]
                )
                days.append(c["date"])
            a = np.array(a)
            v = a.mean(0)
            old = np.array(frozen[fam][name]["per_cell"])[:, 0]
            old_event = np.array([r["brier"] for r in earlier[fam]["per_cell"][name]])
            table[fam][name] = {
                "brier": v[0],
                "integrated_brier": v[1],
                "time_mae": v[2],
                "minus_frozen_time_by_date": paired(a[:, 1] - old, days),
                "minus_frozen_event_by_date": paired(a[:, 0] - old_event, days),
                "per_cell": a.tolist(),
            }
    (DOC / "gain-scores.json").write_text(json.dumps(table, indent=1) + "\n")
    for f, m in table.items():
        print(
            f,
            {
                k: [
                    round(v["brier"], 4),
                    round(v["integrated_brier"], 4),
                    round(v["time_mae"], 2),
                ]
                for k, v in m.items()
            },
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    set_num_threads(3)
    diagnose()
