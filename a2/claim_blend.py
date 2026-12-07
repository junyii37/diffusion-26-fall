"""Exploratory date-held-out incremental value over interpolation on real sweeps."""

import json

import numpy as np

from .claim_recordings import DOC
from .closed_loop_report import paired


def fit_weight(rows):
    # Equal weight per training cell, even with different sweep counts.
    num = np.mean([np.mean((p - base) * (y - base)) for base, p, y in rows])
    den = np.mean([np.mean((p - base) ** 2) for base, p, y in rows])
    return float(np.clip(num / den, 0, 1)) if den else 0.0


def supplement():
    cells = json.loads((DOC / "recordings.json").read_text())
    frozen = json.loads((DOC / "real-predictions.json").read_text())["methods"]
    truth = json.loads((DOC / "real-scores.json").read_text())["observed_counts"]
    with np.load(DOC / "three-observations.npz") as observations:
        observed = observations["counts"]
    methods = [k for k in frozen[0] if k.startswith("frozen/")] + [
        "constant-half",
        "anchor-event-rate",
        "count-poisson",
    ]
    results = {}
    for k in methods:
        rows = []
        for i, (y, forecasts) in enumerate(zip(truth, frozen, strict=True)):
            base = np.array(forecasts["interpolation"]["p"])
            if k == "constant-half":
                p = np.full_like(base, 0.5)
            elif k == "anchor-event-rate":
                p = np.full_like(base, (observed[i] > 0).mean())
            elif k == "count-poisson":
                p = -np.expm1(-np.array(forecasts["interpolation"]["count"]))
            else:
                p = np.array(forecasts[k]["p"])
            rows.append((base, p, np.array(y) > 0))
        details = []
        for i, (base, p, y) in enumerate(rows):
            train = [
                r
                for r, c in zip(rows, cells, strict=True)
                if c["source"] == "iSteps" and c["group"] != cells[i]["group"]
            ]
            a = fit_weight(train)

            def loss(w, base=base, p=p, y=y):
                return float(np.mean((base + w * (p - base) - y) ** 2))

            details.append(
                {
                    "cell": cells[i]["name"],
                    "weight": a,
                    "baseline": loss(0.0),
                    "half": loss(0.5),
                    "heldout": loss(a),
                }
            )
        group_results = {}
        for cohort in sorted({c["source"] for c in cells}):
            ids = [i for i, c in enumerate(cells) if c["source"] == cohort]
            losses = {
                mode: np.array([details[i][mode] for i in ids])
                for mode in ("baseline", "half", "heldout")
            }
            summary = {mode: float(v.mean()) for mode, v in losses.items()}
            if len(ids) > 1:
                summary["heldout_minus_baseline"] = paired(
                    losses["heldout"] - losses["baseline"]
                )
                summary["half_minus_baseline"] = paired(
                    losses["half"] - losses["baseline"]
                )
            group_results[cohort] = summary
        results[k] = {"summary": group_results, "per_cell": details}
    (DOC / "exploratory-blend.json").write_text(json.dumps(results, indent=2) + "\n")
    for k, v in results.items():
        print(k, v["summary"]["iSteps"]["heldout"], v["summary"]["eFEL"]["heldout"])


if __name__ == "__main__":
    supplement()
