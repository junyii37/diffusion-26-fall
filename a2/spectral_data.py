"""Multiscale subthreshold voltage summaries from exactly the same simulated trials."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .active_data import RUN, SPLITS, parameters
from .closed_loop_synapse import trace_features
from .joint_input_data import PRE, WIDTH, physical
from .waveform_data import CURRENTS, measure_voltage

FRESH = {
    "spectral-cal": (1536, 9651721),
    "spectral-test": (2048, 9651743),
    "spectral-repeat": (2048, 9651773),
    "match-test": (2048, 9816143),
    "match-repeat": (2048, 9816157),
}


def multiscale(v):
    result = []
    for w in v[PRE : PRE + 2 * WIDTH].reshape(2, WIDTH):
        clipped = np.minimum(w, -40.0)
        a = clipped.reshape(-1, 4).mean(1)
        # Spectrum of subthreshold fluctuations, raw and differences at several lags.
        spectrum = abs(np.fft.rfft((a - a.mean()) * np.hanning(len(a)))) ** 2
        freq = np.fft.rfftfreq(len(a), 0.001)
        for low, high in ((1, 12), (12, 32), (32, 70), (70, 130), (130, 250), (250, 501)):
            result.append(np.log1p(spectrum[(freq >= low) & (freq < high)].mean()))
        for lag in (1, 2, 4, 8, 16, 32):
            diff = a[lag:] - a[:-lag]
            result.extend((np.sqrt(np.mean(diff**2)), *np.quantile(diff, [0.1, 0.5, 0.9])))
        # Estimate local drift and variability conditional on starting voltage.
        edges = (-np.inf, -80, -70, -60, -50, -40, np.inf)
        for low, high in itertools.pairwise(edges):
            mask = (a[:-2] >= low) & (a[:-2] < high)
            delta = (a[2:] - a[:-2])[mask]
            result.extend(
                (
                    mask.mean(),
                    delta.mean() if len(delta) else 0.0,
                    delta.std() if len(delta) else 0.0,
                )
            )
        segments = clipped.reshape(12, -1)
        result.extend(np.quantile(segments.mean(1), [0.1, 0.25, 0.5, 0.75, 0.9]))
        result.extend(np.quantile(segments.std(1), [0.1, 0.25, 0.5, 0.75, 0.9]))
        result.extend(np.mean(clipped.reshape(8, -1), axis=1))
    return np.r_[trace_features(v), result].astype(np.float32)


def cell(job):
    u, label, seed = job
    par = parameters(u[:5])
    theta = physical(np.r_[u[:3], u[5:]])
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            multiscale(measure_voltage(theta, label, c * (12000 / par[4]), rng, par[3]))
            for c in CURRENTS
        ]
    )


def generate(split, workers):
    n, seed = {**SPLITS, **FRESH}[split]
    rng = np.random.default_rng(seed)
    u = rng.random((n, 9))
    u[:, 5:] *= 0.75
    label = rng.permutation(np.arange(n) % 2)
    seeds = rng.integers(2**32, size=n)
    with ProcessPoolExecutor(workers) as pool:
        f = np.stack(list(pool.map(cell, zip(u, label, seeds, strict=True), chunksize=8)))
    path = RUN / f"spectral-{split}.npz"
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, f=f, unit=u, label=label, seeds=seeds)
    tmp.replace(path)
    print("spectral", split, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=(*SPLITS, *FRESH))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    for s in a.splits:
        generate(s, a.workers)
