"""Describe which parameter coordinates and joint projections three counts constrain."""

import json

import numpy as np
import torch

from .allen_forecast import NAMES
from .cross_current_score import write_json
from .frontier_data import DOCS
from .frontier_design_fit import ART, FAMILIES
from .frontier_design_shift import frozen_models, mixture, samples

NAMES9 = [*NAMES, "log_max_current_density"]


def diagnose():
    cfg = json.loads((DOCS / "design-shift-lock.json").read_text())
    models = frozen_models(ART)
    rng = np.random.default_rng(51192)
    directions = rng.standard_normal((9, 32))
    directions /= np.linalg.norm(directions, axis=0)
    out = {}
    with np.load(DOCS / "replication-truth.npz") as z:
        for f in FAMILIES:
            truth, amps, counts = (z[f + "-" + k] for k in ("true", "currents", "counts"))
            pred = samples(models, amps, counts)
            draws = mixture(pred, cfg["weights"]["diffusion-mixture"], 94473)
            prior = pred["prior"]
            stats = {}
            lo, hi = np.quantile(draws, [0.05, 0.95], axis=1)
            pl, ph = np.quantile(prior, [0.05, 0.95], axis=1)
            err = np.abs(np.median(draws, axis=1) - truth).mean(0)
            prior_err = np.abs(np.median(prior, axis=1) - truth).mean(0)
            for j, name in enumerate(NAMES9):
                stats[name] = {
                    "median_mae": float(err[j]),
                    "prior_median_mae": float(prior_err[j]),
                    "width90": float((hi - lo)[:, j].mean()),
                    "prior_width90": float((ph - pl)[:, j].mean()),
                    "coverage90": float(((lo <= truth) & (truth <= hi))[:, j].mean()),
                }
            # Within a single observation only, so between-cell co-variation cannot dominate.
            centered = draws - draws.mean(1, keepdims=True)
            normed = centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(min=1e-12)
            corr = np.einsum("nsi,nsj->nij", normed, normed)
            pair = {}
            for j in range(1, 9):
                for i in range(j):
                    r = corr[:, i, j]
                    pair[NAMES9[i] + " / " + NAMES9[j]] = {
                        "median": float(np.median(r)),
                        "q10": float(np.quantile(r, 0.1)),
                        "q90": float(np.quantile(r, 0.9)),
                        "median_absolute": float(np.median(abs(r))),
                    }
            projected = draws @ directions
            true_proj = truth @ directions
            low, high = np.quantile(projected, [0.05, 0.95], axis=1)
            cov = ((low <= true_proj) & (true_proj <= high)).mean(0)
            out[f] = {
                "records": len(truth),
                "parameters": stats,
                "within_record_correlations": pair,
                "projected_coverage90": {
                    "directions": len(cov),
                    "mean": float(cov.mean()),
                    "min": float(cov.min()),
                    "max": float(cov.max()),
                },
            }
    write_json(DOCS / "parameter-diagnostics.json", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    diagnose()
