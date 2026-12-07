"""Physical-current HH experiments with variable M current, membrane area and causal prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .closed_loop_synapse import trace_features
from .joint_input_data import PRE, RECORD_DT, physical
from .waveform_data import ACTIONS, CURRENTS, measure_voltage

RUN = Path("runs/active-inference")
ART = Path("artifacts/active-inference")
DOC = Path("docs/active-inference")
NAMES = ("g_Na", "g_K", "g_leak", "g_M", "area")
CUTOFFS = (0.5, 1, 10, 100)
CURRENT_PA = ACTIONS * 120
SPLITS = {
    "train": (4096, 8501219),
    "valid": (768, 8501233),
    "design": (2048, 8501257),
    "select": (768, 8501263),
    "test": (2048, 8501293),
    "repeat": (2048, 8501339),
    "stopping-cal": (1536, 9562861),
}


def parameters(units):
    u = np.asarray(units)
    return np.stack(
        (
            10 + 70 * u[..., 0],
            2 + 13 * u[..., 1],
            0.05 + 0.25 * u[..., 2],
            0.01 * 40 ** u[..., 3],
            8000 + 16000 * u[..., 4],
        ),
        axis=-1,
    )


def prefix_features(buffer, end_ms):
    """Input buffer ends at the decision time. Slice again to allow safe offline replay."""
    last = PRE + round(end_ms / RECORD_DT)
    v = np.asarray(buffer[: last + 1], dtype=np.float64)
    if len(v) != last + 1 or not np.isfinite(v).all() or last <= PRE:
        raise ValueError(
            "A complete finite pre-stimulus baseline and requested prefix are required"
        )
    rest = v[:PRE]
    w = v[PRE:]
    # Fixed relative sample times preserve the initial charging transient at short cutoffs.
    signal = w[np.linspace(0, len(w) - 1, 8).round().astype(int)]
    return np.r_[
        np.mean(rest),
        np.std(rest),
        w[0] - np.mean(rest),
        signal - w[0],
        np.mean(w) - w[0],
        np.std(w),
        np.min(w) - w[0],
        np.max(w) - w[0],
        np.sum((w[:-1] < -10) & (w[1:] >= -10)),
    ].astype(np.float32)


def trials(unit, label, seed, interventions=False):
    cell = parameters(unit[:5])
    theta = physical(np.r_[unit[:3], unit[5:]])
    rng = np.random.default_rng(seed)
    fs, early = [], []
    if not interventions:
        for current in CURRENTS:
            v = measure_voltage(theta, label, current * (12000 / cell[4]), rng, cell[3])
            fs.append(trace_features(v))
            early.append([prefix_features(v, t) for t in CUTOFFS])
        return np.asarray(fs, np.float32), np.asarray(early, np.float32)
    # Reuse every draw, varying only the M conductance; use the positive high second step.
    currents = CURRENTS[5] * (12000 / cell[4])
    pair = [
        measure_voltage(theta, label, currents, np.random.default_rng(seed), gm)
        for gm in (0.01, 0.40)
    ]
    ff = np.stack([trace_features(v) for v in pair])
    return np.mean(abs(pair[1] - pair[0])), ff[:, [2, 22]].sum(1), ff[:, 22] - ff[:, 2]


def row(job):
    return trials(*job)


def generate(split, root, workers):
    n, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    u = rng.random((n, 9))
    u[:, 5:] *= 0.75
    labels = rng.permutation(np.arange(n) % 2)
    seeds = rng.integers(2**32, size=n)
    jobs = zip(u, labels, seeds, strict=True)
    with ProcessPoolExecutor(workers) as pool:
        fs, early = zip(*pool.map(row, jobs, chunksize=8), strict=True)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{split}.tmp.npz"
    np.savez_compressed(
        tmp,
        unit=u,
        label=labels,
        seeds=seeds,
        features=np.stack(fs),
        early=np.stack(early),
        currents_pA=CURRENT_PA,
    )
    tmp.replace(root / f"{split}.npz")
    print("simulated", split, n, flush=True)


def read(root, split):
    with np.load(root / f"{split}.npz") as z:
        return dict(z)


def view(data, kind):
    f = data["features"]
    if kind == "timing":
        return f[:, :, [2, 3, 4, 5, 6, 22, 23, 24, 25, 26]]
    if kind == "waveform":
        return f[:, :, :42]
    if kind == "phase":
        return f
    if kind == "transients":
        return np.concatenate(
            [f, data["early"][:, :, (0, 2, 3), :].reshape(*f.shape[:2], -1)], axis=2
        )
    raise ValueError(kind)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=SPLITS)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    for split in a.splits:
        generate(split, a.run, a.workers)
