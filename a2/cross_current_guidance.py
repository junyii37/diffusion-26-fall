"""Development-only iteration: select real HH parameter vectors using donor-curve guidance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .cross_current_data import cohort
from .cross_current_fit import SEEDS, get_sampler, proposals
from .cross_current_predict import calibrate_curve, shapes
from .cross_current_score import paired, write_json
from .cross_current_sim import curve


def one(job):
    root, key, x, cal, y, donors, seed = job
    a = x[cal]
    empirical = calibrate_curve(shapes(x, a, y, donors), x, cal, y)
    rng = np.random.default_rng([int(key), seed, 22914])
    theta = proposals(get_sampler(root, seed), a, y, 48, rng.integers(2**31))
    result, chosen = rank_candidates(theta, x, cal, y, empirical, rng)
    return dict(cell=key, seed=seed, predictions=result, unit_parameters=chosen)


def rank_candidates(theta, x, cal, y, empirical, rng):
    """Screen and replay a proposal pool using observed anchors and a frozen guide."""
    h = np.setdiff1d(np.arange(len(x)), cal)
    common = rng.integers(2**32, size=len(x))
    library = np.asarray([curve(p, x, common) for p in theta])
    anchor_loss = np.abs(library[:, cal] - y).mean(1)
    guide_loss = np.abs(library[:, h] - empirical[h]).mean(1)
    result = {"donor": empirical.tolist()}
    chosen = {}
    fresh = rng.integers(2**32, size=(4, len(x)))
    for k, loss in (("counts-only", anchor_loss), ("donor-guided", anchor_loss + guide_loss)):
        # Same four new current-noise streams for both ensembles.
        elite = theta[np.argsort(loss, kind="stable")[:4]]
        pred = np.median(np.array([curve(t, x, s) for t, s in zip(elite, fresh)]), axis=0)
        result[k] = pred.tolist()
        chosen[k] = elite.tolist()
    return result, chosen


def run(root, dest, workers):
    cells = [c for c in cohort(root) if c["dev"]]
    donors = [(c["cell"], c["x"] / c["x"][-1], c["y"]) for c in cells]
    jobs = [
        (
            root,
            c["cell"],
            c["x"] / c["x"][-1],
            c["cal"],
            c["y"][c["cal"]],
            [d for d in donors if d[0] != c["cell"]],
            s,
        )
        for c in cells
        for s in SEEDS
    ]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = list(pool.map(one, jobs))
    errors = {k: [] for k in ["donor", "counts-only", "donor-guided"]}
    for c in cells:
        h = c["held"]
        y = c["y"][h]
        runs = [r["predictions"] for r in outputs if r["cell"] == c["cell"]]
        for k in errors:
            errors[k].append(float(np.mean([np.mean(abs(np.asarray(p[k])[h] - y)) for p in runs])))
    indices = np.random.default_rng(611).integers(len(cells), size=(10000, len(cells)))
    write_json(
        dest / "development-guidance.json",
        dict(
            stage="exploratory, development specimens only",
            cells=len(cells),
            draws=48,
            elites=4,
            held_points=sum(len(c["held"]) for c in cells),
            mae={k: float(np.mean(v)) for k, v in errors.items()},
            guided_minus_counts=paired(
                np.asarray(errors["donor-guided"]) - errors["counts-only"], indices
            ),
            guided_minus_donor=paired(np.asarray(errors["donor-guided"]) - errors["donor"], indices),
        ),
    )
    write_json(root / "development-guidance-candidates.json", outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--output", type=Path, default=Path("docs/cross-current"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.run, args.output, args.workers)
