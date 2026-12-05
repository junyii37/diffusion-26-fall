"""A nine-parameter mechanistic prior for a one-second firing-current curve."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from . import hh

GRID = np.linspace(0, 1, 13)
# The first eight entries use the upstream Allen HH bounds, the last is the log
# current density at the protocol maximum, absorbing the unknown cell area.
from .allen_forecast import HIGH, LOW

LOW9 = np.r_[LOW, np.log(0.5)]
HIGH9 = np.r_[HIGH, np.log(40.0)]
DT = 0.05
SIZE = 6144
BANK_SEED = 12231


@njit(cache=True)
def count_spikes(v, dt):
    # Upward crossings with minimum separation; evaluate the full 1.5 s archive window.
    count = 0
    last = -100000
    for i in range(1, len(v)):
        if v[i - 1] < -10 <= v[i] and (i - last) * dt > 0.5:
            count += 1
            last = i
    return count


def curve(unit, levels, seeds, dt=DT):
    theta = LOW9 + (HIGH9 - LOW9) * unit
    on, off = round(270 / dt), round(1270 / dt)
    current = np.zeros(round(1500 / dt) + 1)
    result = np.empty(len(levels))
    for i, (level, seed) in enumerate(zip(levels, seeds, strict=True)):
        current[on:off] = level * np.exp(theta[-1])
        v = hh.simulate(theta[:8], int(seed), current, dt, initial_voltage=-70.0)
        result[i] = count_spikes(v, dt)
    return result


def chunk(args):
    params, seeds = args
    return np.stack([curve(p, GRID, s) for p, s in zip(params, seeds)])


def bank(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "bank.npz"
    if target.exists():
        with np.load(target) as z:
            if z["curves"].shape != (SIZE, len(GRID)) or int(z["seed"]) != BANK_SEED:
                raise ValueError("Unexpected current-response bank")
        return
    rng = np.random.default_rng(BANK_SEED)
    params = rng.random((SIZE, 9))
    seeds = rng.integers(2**32, size=(SIZE, len(GRID)), dtype=np.uint32)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = np.concatenate(
            list(pool.map(chunk, zip(np.array_split(params, 32), np.array_split(seeds, 32))))
        )
    tmp = folder / "bank.tmp.npz"
    np.savez_compressed(tmp, params=params, curves=values, seeds=seeds, grid=GRID, seed=BANK_SEED)
    tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    bank(args.run, args.workers)
