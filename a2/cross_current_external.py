"""Replication with independently tabulated sweep counts and two waveform checks."""

import argparse
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from . import hh
from .cross_current_data import MANIFEST, OLD, REV, cohort, split
from .cross_current_fit import SEEDS, get_sampler, proposals
from .cross_current_predict import POP, evolve, run_cell
from .cross_current_score import score, write_json
from .cross_current_sim import DT, HIGH9, LOW9, count_spikes

RAW_REV = "5e7a86282adb9d4603b5546ac5d8dad59aec7cc0"
RAW = {
    "480353286": "1fb9c14a5bd0a3ea16ab5d8821adaed650c4ba5f",
    "485574832": "86012c00097936e9b9926db57af1ccb2256cba79",
}


def blob(path, url, digest):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as resp:
            raw = resp.read()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != digest:
        raise ValueError(f"Archive mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return raw


def metadata(root):
    groups = {}
    for item in json.loads(MANIFEST.with_name("metadata-blobs.json").read_text()):
        path = item["path"]
        name = path.split("/")[-2]
        data = json.loads(
            blob(
                root / "sweep-meta" / f"{name}.json",
                f"https://raw.githubusercontent.com/OpenSourceBrain/AllenInstituteNeuroML/{REV}/{path}",
                item["blob"],
            )
        )
        cell = item["cell"]
        if any(str(row["specimen_id"]) != cell for row in data):
            raise ValueError("Wrong metadata specimen")
        rows = groups.setdefault(cell, {})
        for row in data:
            amp = row["stimulus_absolute_amplitude"]
            if (
                row["stimulus_name"] != "Long Square"
                or amp is None
                or amp <= 0
                or row["stimulus_duration"] is None
                or abs(row["stimulus_duration"] - 1) > 0.02
            ):
                continue
            record = (round(amp, 3), row["num_spikes"])
            idx = row["sweep_number"]
            if idx in rows and rows[idx] != record:
                raise ValueError("Duplicate sweep with conflicting values")
            rows[idx] = record
    return groups


def external_cohort(root, groups=None):
    groups = metadata(root) if groups is None else groups
    known = set(json.loads(MANIFEST.read_text())) | set(map(str, OLD))
    cells = []
    for cell, rows in sorted(groups.items()):
        if cell in known:
            continue
        observed = {}
        for amp, count in rows.values():
            if count is not None:
                observed.setdefault(amp, []).append(count)
        x = np.array(sorted(observed))
        if len(x) < 6:
            continue
        cal, held = split(len(x))
        cells.append(
            dict(
                cell=cell,
                x=x,
                y=np.array([np.median(observed[a]) for a in x]),
                cal=cal,
                held=held,
                dev=False,
                source="external",
                sweeps=len(rows),
                missing=sum(n is None for _, n in rows.values()),
            )
        )
    return cells


def audit_overlaps(root, groups):
    pred, labels = [], []
    missing = 0
    for cell, rows in groups.items():
        path = root / "sources" / f"{cell}.json"
        if not path.exists():
            continue
        sweeps = json.loads(path.read_text())["sweeps"]
        for n, (amp, count) in rows.items():
            row = sweeps.get(str(n))
            if row is None or abs(row["sweep_metadata"]["aibs_stimulus_amplitude_pa"] - amp) > 0.01:
                continue
            true = row["pyelectro_iclamp_analysis"].get(f"{n}:max_peak_no")
            if true is None:
                continue
            if count is None:
                missing += 1
            else:
                pred.append(count)
                labels.append(true)
    d = np.abs(np.array(pred) - labels)
    return dict(paired=len(d), exact=int((d == 0).sum()), count_mae=float(d.mean()), null_matches=missing)


def raw_stats(v, dt):
    on, off = round(270 / dt), round(1270 / dt)
    rest = float(np.median(v[round(100 / dt) : on]))
    stim = v[on:off]
    spikes = np.where((stim[:-1] < -10) & (stim[1:] >= -10))[0] + 1
    return dict(
        count=int(count_spikes(v[: round(1500 / dt)], dt)),
        depolarization_mV=float(stim.mean() - rest),
        first_spike_ms=float(spikes[0] * dt) if len(spikes) else None,
    )


def waveform(root, c, seed, folder):
    cell = c["cell"]
    url = f"https://raw.githubusercontent.com/mackelab/jaxley_experiments/{RAW_REV}/nex/fig3_l5pc/notebooks/03_allen_fits/cell_types/specimen_{cell}/ephys_01.pkl"
    data = pickle.loads(blob(root / "raw" / f"{cell}.pkl", url, RAW[cell]))
    t = data["time"] * 1000
    amp = data["stimulus"] * 1000
    peak = float(amp.max())
    active = np.flatnonzero(amp > peak * 0.5)
    dt = float((t[-1] - t[0]) / (len(t) - 1))
    if not np.allclose([t[active[0]], t[active[-1]] + dt], [270, 1270], atol=0.02) or not np.allclose(
        amp[active], peak
    ):
        raise ValueError("Expected a single one-second square pulse")
    x = c["x"]
    cal = c["cal"]
    y = c["y"][cal]
    a = x[cal] / x[-1]
    if np.any(np.isclose(x[cal], peak, atol=0.05)):
        raise ValueError("Raw response overlaps calibration current")
    observed = np.asarray(data["response"], dtype=float) - 14.0
    target = raw_stats(observed, dt)
    rng = np.random.default_rng([int(cell), seed, 842])
    fit_noise = rng.integers(2**32, size=3)
    rng.integers(2**32, size=(POP, len(x)))
    de_seed = int(rng.integers(2**32))
    initial = proposals(get_sampler(root, seed), a, y, POP, de_seed)
    pts = evolve(initial, a, y, fit_noise, np.random.default_rng(de_seed))[96][0]
    outcomes = []
    traces = []
    for j, p in enumerate(pts):
        physical = LOW9 + (HIGH9 - LOW9) * p
        current = np.zeros(round(1500 / DT) + 1)
        current[round(270 / DT) : round(1270 / DT)] = peak / x[-1] * np.exp(physical[-1])
        v = hh.simulate(physical[:8], int(rng.integers(2**32)), current, DT, -70.0)
        outcomes.append(raw_stats(v, DT))
        traces.append(v[::4])
    # Absolute timing of individual spikes is not constrained by three counts.
    if seed == SEEDS[0]:
        match = np.arange(len(traces[0])) * 0.2
        np.savez_compressed(
            folder / f"raw-{cell}.npz", t=match, obs=np.interp(match, t, observed), model=traces
        )
    return dict(
        cell=cell,
        seed=seed,
        raw_pA=peak,
        calibration_pA=x[cal].tolist(),
        calibration_count=y.tolist(),
        target=target,
        draws=outcomes,
    )


def run(root, workers):
    dev = cohort(root)
    groups = metadata(root)
    external = external_cohort(root, groups)
    donors = [(r["cell"], r["x"] / r["x"][-1], r["y"]) for r in dev if r["dev"]]
    folder = root / "predictions" / "external"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [
        (root, c["cell"], c["x"], c["cal"], c["y"][c["cal"]], "external", seed, donors)
        for c in external
        for seed in SEEDS
    ]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_cell, jobs))
    results = [waveform(root, c, s, folder) for c in [*dev, *external] if c["cell"] in RAW for s in SEEDS]
    write_json(folder / "waveforms.json", dict(cases=results, overlap=audit_overlaps(root, groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("docs/cross-current/external"))
    args = parser.parse_args()
    run(args.run, args.workers)
    score(args.run, args.output, external_cohort(args.run))
