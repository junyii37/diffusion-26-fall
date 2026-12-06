"""Two-window latent input rates and HH conductances observed through voltage alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import hh

RUN = Path("runs/joint-input")
DOC = Path("docs/joint-input")
ART = Path("artifacts/joint-input")
NAMES = ("g_Na", "g_K", "g_leak", "E_early", "I_early", "E_late", "I_late")
LOW = np.array([10, 2, 0.05, 200, 200, 200, 200])
HIGH = np.array([80, 15, 0.30, 1000, 1000, 1000, 1000])
DT, RECORD_DT, REST, WINDOW = 0.05, 0.25, 50, 240
N0, NW = round(REST / DT), round(WINDOW / DT)
PRE, WIDTH = round(REST / RECORD_DT), round(WINDOW / RECORD_DT)
SPLITS = {"train": (8192, 113579), "valid": (1024, 429196), "test": (1024, 621483)}


def physical(unit):
    return LOW + np.asarray(unit) * (HIGH - LOW)


def membrane(cell, current, seed):
    intrinsic = [*cell, 0.07, 600, 60, 0.1, 70]
    return hh.simulate(intrinsic, seed, current, DT)


def events(rates, rng):
    return np.concatenate([rng.poisson(rate * DT / 1000, NW) for rate in rates])


def drive(exc, inh, mismatch=False):
    decay = np.exp(-DT / 5)
    if mismatch:

        def kernel(counts, tau):
            d = np.exp(-DT / tau)
            return lfilter([1.5 * (1 - d) / (1 - decay)], [1, -d], counts)

        signal = kernel(exc, 3) - kernel(inh, 8)
    else:
        signal = lfilter([1.5], [1, -decay], exc - inh)
    return np.r_[np.zeros(N0), 3 + signal, 0.0]


def observe(cell, current, seed, sensor_noise):
    voltage = membrane(cell, current, seed)[:: round(RECORD_DT / DT)]
    return voltage + 0.25 * sensor_noise


def recording(unit, seed, mismatch=False, common_rate=0):
    cell = physical(unit)
    rng = np.random.default_rng(seed)
    exc = events(cell[[3, 5]], rng)
    inh = events(cell[[4, 6]], rng)
    pulse = drive(exc, inh, mismatch)
    mseed = int(rng.integers(2**31))
    sensor = rng.standard_normal(PRE + 2 * WIDTH + 1)
    voltage = observe(cell[:3], pulse, mseed, sensor)
    if common_rate:
        shared = events([common_rate, common_rate], rng)
        paired = drive(exc + shared, inh + shared)
        return voltage, observe(cell[:3], paired, mseed, sensor), shared
    return voltage


def features(voltage):
    v = np.asarray(voltage)
    if v.shape != (PRE + WIDTH * 2 + 1,) or not np.isfinite(v).all():
        raise ValueError("Expected 2,121 finite voltage samples at 0.25 ms")
    spike_idx = np.flatnonzero((v[:-1] < -10) & (v[1:] >= -10)) + 1
    spike_idx = spike_idx[np.diff(spike_idx, prepend=-100) > 2]
    full = [np.median(v[:PRE]), np.std(v[:PRE])]
    spike = []
    for start in (PRE, PRE + WIDTH):
        trace = v[start : start + WIDTH]
        t = spike_idx[(spike_idx >= start) & (spike_idx < start + WIDTH)] - start
        isi = np.diff(t) * RECORD_DT
        sp = [
            len(t),
            (t[0] * RECORD_DT if len(t) else WINDOW),
            (np.median(isi) if len(isi) else WINDOW),
            (np.std(isi) if len(isi) else 0),
            np.sum(t < WIDTH // 2),
        ]
        spike.extend(sp)
        sub = np.minimum(trace, -35)
        smooth = sub.reshape(-1, 4).mean(1)
        slopes = np.diff(smooth)
        full.extend(
            [
                *sp,
                *np.quantile(trace, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]),
                trace.mean(),
                trace.std(),
                slopes.std(),
                *np.quantile(slopes, [0.10, 0.90]),
                np.max(np.diff(trace)) / RECORD_DT,
                *(np.mean((smooth[k:] - smooth[:-k]) ** 2) for k in (2, 5, 15)),
            ]
        )
    return np.array(full, dtype=np.float32), np.array(spike, dtype=np.float32)


def probe(cell, seed):
    current = np.r_[np.zeros(N0), np.full(NW, 6.0), 0.0]
    v = membrane(cell, current, seed)
    return int(np.sum((v[N0:-1] < -10) & (v[N0 + 1 :] >= -10)))


def simulate_one(job):
    p, seed, mismatch = job
    return features(recording(p, seed, mismatch))


def generate(split, root, workers):
    n, seed = SPLITS["test" if split == "shift" else split]
    rng = np.random.default_rng(seed)
    unit = rng.random((n, 7))
    seeds = rng.integers(2**32, size=n)
    jobs = [(u, int(s), split == "shift") for u, s in zip(unit, seeds, strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        full, spikes = zip(*pool.map(simulate_one, jobs, chunksize=16), strict=True)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{split}.tmp.npz"
    np.savez_compressed(tmp, unit=unit, full=np.stack(full), spikes=np.stack(spikes), seeds=seeds)
    tmp.replace(root / f"{split}.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=(*SPLITS, "shift"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    generate(args.split, args.run, args.workers)
