"""Paired potential responses to two-window current waveforms in simulated HH cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .closed_loop_synapse import trace_features, voltage_with_current
from .joint_input_data import DT, N0, NW, PRE, WIDTH, events, physical

RUN = Path("runs/waveform-design")
DOC = Path("docs/waveform-design")
ART = Path("artifacts/waveform-design")
SPLITS = {
    "train": (2048, 2630041),
    "validation": (384, 2630047),
    "design": (1024, 2630051),
    "test": (1024, 2630063),
    "repeat": (1024, 2630087),
    "joint-test": (1024, 3441167),
    "joint-repeat": (1024, 3441191),
}
# The first trial is separate, including when the same positive step is repeated.
ACTIONS = np.array(
    [(s * a, t * a) for a in (3, 9) for s, t in ((1, 1), (-1, -1), (1, -1), (-1, 1))]
)
STEPS = np.flatnonzero(ACTIONS[:, 0] == ACTIONS[:, 1])
NAMES = [f"{left:+d}/{right:+d}" for left, right in ACTIONS]
CURRENTS = [np.r_[np.zeros(N0), np.repeat(levels, NW)] for levels in [(3, 3), *ACTIONS]]


def measure_voltage(theta, label, current, rng, g_m=0.07):
    decay = np.exp(-DT / 5)
    exc = events(theta[[3, 5]], rng)
    inh = events(theta[[4, 6]], rng)
    common = events([200, 200], rng) * label
    ge = np.r_[np.zeros(N0), lfilter([1.5 / 65], [1, -decay], exc + common)]
    gi = np.r_[np.zeros(N0), lfilter([1.5 / 15], [1, -decay], inh + common)]
    voltage = voltage_with_current(theta[:3], ge, gi, current, rng.standard_normal(len(ge)), g_m)
    sensor = rng.normal(0, 0.25, PRE + 2 * WIDTH + 1)
    return voltage[::5] + sensor


def record_cell(job):
    unit, label, seed = job
    theta = physical(unit)
    rng = np.random.default_rng(seed)
    rows = [trace_features(measure_voltage(theta, label, current, rng)) for current in CURRENTS]
    return np.asarray(rows, dtype=np.float32)


def generate(split, root, workers):
    n, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    unit = rng.random((n, 7))
    unit[:, 3:] *= 0.75
    label = rng.permutation(np.tile([0, 1], n // 2))
    seeds = rng.integers(2**32, size=n)
    with ProcessPoolExecutor(workers) as pool:
        features = np.stack(
            list(pool.map(record_cell, zip(unit, label, seeds, strict=True), chunksize=8))
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Nonfinite response in {split}")
    root.mkdir(parents=True, exist_ok=True)
    temp = root / f"{split}.tmp.npz"
    np.savez_compressed(
        temp, features=features, unit=unit, label=label, seeds=seeds, actions=ACTIONS
    )
    temp.replace(root / f"{split}.npz")
    print(split, features.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for split in args.splits:
        generate(split, args.run, args.workers)
