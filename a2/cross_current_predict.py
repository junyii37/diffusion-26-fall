"""Blind cross-current forecasts. Worker receives the three calibration responses only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .cross_current_data import cohort
from .cross_current_fit import SEEDS, get_sampler, proposals
from .cross_current_sim import GRID, curve

POP, BUDGET, ELITE = 16, 96, 4
SNAPSHOTS = (16, 48, 96)


def linear(x, a, y):
    pred = np.interp(x, a, y)
    high = x > a[-1]
    pred[high] = y[-1] + (x[high] - a[-1]) * (y[-1] - y[-2]) / (a[-1] - a[-2])
    return pred.clip(0)


def power(x, a, y):
    # Profile over threshold and exponent; solve the nonnegative scale analytically.
    thresholds = np.linspace(0, a[-1], 121)
    exponents = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    t, p = np.meshgrid(thresholds, exponents)
    t, p = t.ravel(), p.ravel()
    design = np.maximum(0, a[None, :] - t[:, None]) ** p[:, None]
    scale = (design @ y) / (np.sum(design**2, axis=1).clip(1e-12))
    idx = np.argmin(np.sum((scale[:, None] * design - y) ** 2, axis=1))
    return scale[idx] * np.maximum(0, x - t[idx]) ** p[idx]


def shapes(x, a, y, donors):
    candidates = []
    for _, dx, dy in donors:
        shape = np.interp(x, dx, dy)
        f = np.interp(a, dx, dy)
        gain = max(0, np.dot(f - f.mean(), y - y.mean()) / max(np.sum((f - f.mean()) ** 2), 1e-8))
        offset = y.mean() - gain * f.mean()
        error = np.mean(abs(offset + gain * f - y))
        candidates.append((error, (offset + gain * shape).clip(0)))
    best = sorted(candidates, key=lambda k: k[0])[:5]
    return np.median([v for _, v in best], axis=0)


def calibrate_curve(raw, x, cal, y):
    return np.maximum(0, raw + np.interp(x, x[cal], y - raw[cal]))


def evolve(initial, amps, y, sim_seeds, rng):
    """DE/rand/1/bin, common wave noise, identical objective and candidate count per arm."""
    pool = initial.copy()

    def objective(points):
        return np.array([np.abs(curve(p, amps, sim_seeds) - y).mean() for p in points])

    loss = objective(pool)

    def best():
        ids = np.argsort(loss, kind="stable")[:ELITE]
        return pool[ids].copy(), float(loss[ids[0]])

    history = {POP: best()}
    for calls in range(2 * POP, BUDGET + 1, POP):
        mutant = np.empty_like(pool)
        for i in range(POP):
            j, k, l = rng.choice(np.delete(np.arange(POP), i), 3, replace=False)
            donor = np.clip(pool[j] + 0.7 * (pool[k] - pool[l]), 0, 1)
            mask = rng.random(pool.shape[1]) < 0.8
            mask[rng.integers(pool.shape[1])] = True
            mutant[i] = np.where(mask, donor, pool[i])
        new_loss = objective(mutant)
        keep = new_loss < loss
        pool[keep], loss[keep] = mutant[keep], new_loss[keep]
        if calls in SNAPSHOTS:
            history[calls] = best()
    return history


def run_cell(args):
    root, cell, xpa, cal, y, split, seed, donors = args
    path = root / "predictions" / split / f"{cell}-{seed}.json"
    x = xpa / xpa[-1]
    a = x[cal]
    rng = np.random.default_rng([int(cell), seed, 842])
    # Independent common seeds for screening and prediction.
    fit_noise = rng.integers(2**32, size=3)
    eval_noise = rng.integers(2**32, size=(POP, len(x)))
    de_seed = int(rng.integers(2**32))
    with np.load(root / "bank.npz") as bank:
        values, params = bank["curves"], bank["params"]
    local = np.stack([np.interp(a, GRID, v) for v in values])
    ids = np.argsort(np.abs(local - y).mean(1), kind="stable")[:64]
    starts = {
        "prior": rng.random((POP, 9)),
        "ABC": params[rng.choice(ids, POP, replace=False)],
        "diffusion": proposals(get_sampler(root, seed), a, y, POP, de_seed),
    }
    preds = {
        "nearest-current": y[np.argmin(abs(x[:, None] - a), axis=1)],
        "linear": linear(x, a, y),
        "power-law": power(x, a, y),
        "shape-library": shapes(x, a, y, donors),
    }
    train_loss = {}
    # A draw may survive several budgets. Cache the replay only for the same slot and parameter vector.
    memo = {}

    def forecast(points):
        waves = []
        for i, p in enumerate(points):
            key = (i, p.tobytes())
            if key not in memo:
                memo[key] = curve(p, x, eval_noise[i])
            waves.append(memo[key])
        return np.median(waves, axis=0)

    for name, initial in starts.items():
        raw = forecast(initial)
        preds[name] = raw
        preds[name + "+residual"] = calibrate_curve(raw, x, cal, y)
        history = evolve(initial, a, y, fit_noise, np.random.default_rng(de_seed))
        for budget, (points, loss) in history.items():
            key = f"DE-{name}-{budget}"
            f = forecast(points)
            preds[key] = f
            preds[key + "+residual"] = calibrate_curve(f, x, cal, y)
            train_loss[key] = loss
    if any(not np.isfinite(v).all() for v in preds.values()):
        raise ValueError(f"Nonfinite forecasts for {cell}")
    result = dict(
        cell=cell,
        seed=seed,
        cal=cal.tolist(),
        x=xpa.tolist(),
        observed=y.tolist(),
        predictions={k: v.tolist() for k, v in preds.items()},
        training_mae=train_loss,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    tmp.replace(path)


def run(root, split, workers):
    if split == "test" and not (root / "development-lock.json").exists():
        raise ValueError("Fit and save the development mixing weights first")
    cells = cohort(root)
    donors = [(r["cell"], r["x"] / r["x"][-1], r["y"]) for r in cells if r["dev"]]
    jobs = []
    for c in cells:
        if c["dev"] != (split == "dev"):
            continue
        d = [q for q in donors if q[0] != c["cell"]]
        for seed in SEEDS:
            jobs.append((root, c["cell"], c["x"], c["cal"], c["y"][c["cal"]], split, seed, d))
    (root / "predictions" / split).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(run_cell, jobs):
            pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.run, args.split, args.workers)
