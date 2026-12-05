"""Audit marginal, rank-calibrated intervals on fresh prior-predictive records."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import hh
from .data import generate
from .evaluation import draw
from .models import load_models


def depth_cutoffs(draws, truth, level=0.9):
    """Split-conformal order statistic, separately for each parameter."""
    depth = np.minimum((draws <= truth[:, None]).sum(1), (draws >= truth[:, None]).sum(1))
    n = len(depth)
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return np.zeros(truth.shape[1], dtype=int)
    return np.sort(depth, axis=0)[n - k]


def calibrated_bounds(draws, cutoffs):
    ordered = np.sort(draws, axis=1)
    lower = np.broadcast_to(hh.LOW, (len(draws), len(hh.LOW))).copy()
    upper = np.broadcast_to(hh.HIGH, lower.shape).copy()
    # Depth zero includes the full prior, even beyond the extreme sampled values.
    for j, cutoff in enumerate(cutoffs):
        if cutoff:
            lower[:, j] = ordered[:, cutoff - 1, j]
            upper[:, j] = ordered[:, -cutoff, j]
    return lower, upper


def describe(bounds, truth):
    lower, upper = bounds
    return dict(covered=((lower <= truth) & (truth <= upper)).sum(0).tolist(),
                mean_width_fraction=((upper - lower) / (hh.HIGH - hh.LOW)).mean(0).tolist())


def audit(root, seed):
    folder = root / f"seed-{seed}"
    path = folder / "interval-audit"
    fresh_seed = seed + 10000
    if not (path / "data.npz").exists():
        generate(path, 256, 256, fresh_seed)
    nets, ckpt = load_models(folder / "full-8192")
    if ckpt["observation"] != "full" or ckpt["seed"] != seed:
        raise ValueError("Expected frozen full-summary model for this seed")
    with np.load(path / "data.npz") as data:
        cal_truth, test_truth = data["theta_train"], data["theta_test"]
        contexts = np.concatenate((data["x_train"], data["x_test"]))
        if int(data["seed"]) != fresh_seed or (len(cal_truth), len(test_truth)) != (256, 256):
            raise ValueError("Unexpected calibration or audit sample")
    seeds = np.random.default_rng([fresh_seed, 927]).integers(0, 2**32, len(contexts))
    metrics = {}
    for method in ("NPE", f"NPSE-{ckpt['teacher_steps']}", "Student-1"):
        samples = []
        for x, rnd in zip(contexts, seeds):
            torch.manual_seed(int(rnd))
            samples.append(draw(method, nets, x, 256))
        samples = np.stack(samples)
        if not np.isfinite(samples).all():
            raise ValueError(f"Nonfinite {method} samples")
        cal, test = np.split(samples, [len(cal_truth)])
        cutoffs = depth_cutoffs(cal, cal_truth)
        metrics[method] = dict(cutoffs=cutoffs.tolist(),
                               raw=describe(np.quantile(test, [0.05, 0.95], axis=1), test_truth),
                               adjusted=describe(calibrated_bounds(test, cutoffs), test_truth))
    result = dict(fit_seed=seed, fresh_seed=fresh_seed, calibration_records=len(cal_truth),
                  audit_records=len(test_truth), draws=256, methods=metrics)
    (path / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.root, args.seed)
