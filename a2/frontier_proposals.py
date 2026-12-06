"""Matched physical HH proposal experiments for three-count forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .cross_current_fit import get_sampler, proposals
from .cross_current_sim import GRID, curve
from .frontier_data import ROOT, allen

FROZEN = Path("artifacts/cross-current")
N = 16
# Placing the count in the directory prevents mixing caches from other budgets.
CACHE = "hh16-s71-v1"


@lru_cache(maxsize=1)
def frozen():
    with np.load(FROZEN / "bank.npz") as bank:
        bank_curves, params = bank["curves"], bank["params"]
    return get_sampler(FROZEN, 71), bank_curves, params


def draw_one(job):
    root, key, amp, cal, y = job
    path = root / CACHE / f"{key}.npz"
    x = amp / amp[-1]
    if path.exists():
        with np.load(path) as saved:
            np.testing.assert_array_equal(x, saved["x"])
            np.testing.assert_array_equal(y, saved["anchors"])
        return
    net, bank_curves, params = frozen()
    rng = np.random.default_rng([int(key), 71, 120431])
    diffusion = proposals(net, x[cal], y, N, rng.integers(2**31))
    # Linear interpolation for all bank rows on the regular 13-current grid.
    pos = x[cal] * (len(GRID) - 1)
    k = np.minimum(pos.astype(int), len(GRID) - 2)
    values = bank_curves[:, k] + (pos - k) * (bank_curves[:, k + 1] - bank_curves[:, k])
    shortlist = np.argsort(abs(values - y).mean(1), kind="stable")[:64]
    abc = params[rng.choice(shortlist, N, replace=False)]
    noise = rng.integers(2**32, size=len(x))
    # Shared screening streams and separate matched replay streams. Keeping all
    # candidates allows later guide ablations without seeing a target response.
    replay_noise = rng.integers(2**32, size=(N, len(x)))
    arrays = {}
    for name, theta in (("diff", diffusion), ("abc", abc)):
        arrays[name + "_screen"] = np.stack([curve(p, x, noise) for p in theta])
        arrays[name + "_replay"] = np.stack([curve(p, x, s) for p, s in zip(theta, replay_noise)])
        arrays[name + "_theta"] = theta
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x=x, anchors=y, **arrays)
    tmp.replace(path)


def run(root, cells, workers):
    (root / CACHE).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    jobs = [(root, c.key, c.amp, c.cal, c.counts[c.cal]) for c in cells]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(draw_one, jobs):
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    development, _ = allen(args.run)
    run(args.run, development, args.workers)
