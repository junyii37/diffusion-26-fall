"""Fresh exact HH trials and a mask that separates queryable and evaluation currents."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cross_current_sim import GRID, curve


def generate(path, seed=2480321, size=512):
    rng = np.random.default_rng(seed)
    units = rng.random((size, 9))
    seeds = rng.integers(2**32, size=(len(units), 12), dtype=np.uint32)
    with ProcessPoolExecutor(max_workers=2) as pool:
        ys = np.stack(list(pool.map(curve, units, [GRID[1:]] * len(units), seeds, chunksize=8)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, units=units, amps=GRID[1:], counts=ys, seeds=seeds)
    tmp.replace(path)


def split_currents(amps):
    if len(amps) < 6 or (np.diff(amps) <= 0).any():
        raise ValueError("Need at least six distinct, ordered currents")
    ids = np.arange(len(amps))
    query = np.union1d(ids[::2], ids[-1:])
    return query, np.setdiff1d(ids, query)


class Reveal:
    """The experimenter can call only the query port, once per allowed current."""

    def __init__(self, query, responses):
        self.allowed = set(map(int, query))
        self._responses = responses
        self.history = {}

    def read(self, idx):
        if idx not in self.allowed or idx in self.history:
            raise ValueError("Duplicate or reserved current request")
        self.history[int(idx)] = float(self._responses[idx])
        return self.history[int(idx)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/closed-loop/fresh.npz"))
    cli.add_argument("--seed", type=int, default=2480321)
    cli.add_argument("--size", type=int, default=512)
    args = cli.parse_args()
    generate(args.out, args.seed, args.size)
