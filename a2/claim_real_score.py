"""Score the archived real forecasts against previously withheld voltage responses."""

import hashlib
import json

import numpy as np

from .claim_recordings import DOC, read_sweep
from .closed_loop_report import paired


def score():
    cells = json.loads((DOC / "recordings.json").read_text())
    path = DOC / "real-predictions.json"
    pred = json.loads(path.read_text())
    assert pred["cell_order"] == [c["name"] for c in cells]
    truth = [np.array([read_sweep(r)[1] for r in cell["targets"]]) for cell in cells]
    metrics = {}
    for method in pred["methods"][0]:
        rows = []
        for i, (y, cell) in enumerate(zip(truth, cells, strict=True)):
            p = np.array(pred["methods"][i][method]["p"])
            pred_count = np.array(pred["methods"][i][method]["count"])
            assert (
                p.shape == y.shape == pred_count.shape
                and ((p >= 0) & (p <= 1)).all()
                and np.isfinite(pred_count).all()
            )
            loss = (p - (y > 0)) ** 2
            err = abs(pred_count - y)
            mask = np.isclose(
                [r["amp"] for r in cell["targets"]], 200, rtol=0, atol=0.01
            )
            rows.append(
                {
                    "brier": float(loss.mean()),
                    "mae": float(err.mean()),
                    "rate": float((y > 0).mean()),
                    "mean_prediction": float(p.mean()),
                    "brier_200": float(loss[mask].mean()) if mask.any() else None,
                }
            )
        metrics[method] = rows
    sums = {}
    for cohort in sorted({c["source"] for c in cells}):
        ix = [i for i, c in enumerate(cells) if c["source"] == cohort]
        days = np.array([cells[i]["group"] for i in ix])

        def col(k, m, indices=tuple(ix)):
            return np.array([metrics[k][i][m] for i in indices])

        methods = {}
        for k in metrics:
            d = col("frozen/diffusion", "brier") - col(k, "brier")
            r = {
                m: float(col(k, m).mean())
                for m in ("brier", "mae", "rate", "mean_prediction")
            }
            if cohort == "iSteps":
                r["brier_200"] = float(col(k, "brier_200").mean())
                r["diffusion_minus_brier"] = paired(d)
                r["date_brier"] = {
                    day: float(col(k, "brier")[days == day].mean())
                    for day in np.unique(days)
                }
                r["leave_date_out_brier"] = {
                    day: float(col(k, "brier")[days != day].mean())
                    for day in np.unique(days)
                }
            methods[k] = r
        sums[cohort] = {
            "n_cells": len(ix),
            "n_sweeps": sum(len(truth[i]) for i in ix),
            "methods": methods,
        }
    (DOC / "real-scores.json").write_text(
        json.dumps(
            {
                "forecast_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "summary": sums,
                "cell_metrics": metrics,
                "observed_counts": [y.tolist() for y in truth],
            },
            indent=2,
        )
        + "\n"
    )
    for g, v in sums.items():
        print(
            g,
            [
                (k, round(m["brier"], 4), round(m["mae"], 2))
                for k, m in v["methods"].items()
            ],
        )


if __name__ == "__main__":
    score()
