"""Replay withheld half-sweeps for every cell in the pinned eLife archive."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from sbi.inference import NPSE

from . import hh
from .allen_check import ARCHIVE, decode_sweep
from .allen_forecast import HIGH, LOW, early_batch, intervals, sample, stimulus_features
from .models import builders, to_latent
from .replication import SEEDS

# Areas from 6_allen/01_model_fitting.ipynb, archive order, sha256 of pinned Git blobs.
CELLS = [
    (518290966, 57, 0.0234 / 126, "bfbee25287f1b90c3156c7970ecbd304a7babc735adfcea4d6a77d9126f460e0"),
    (509881736, 39, 0.0153 / 184, "7b4d78d4530e497cd203b928726041ecd60b7bbadf43e856538523f435fa7739"),
    (566517779, 46, 0.0195 / 198, "ff7546accfa4dc3cde2c2dbd1ca73e6990d9362e7cad46c3f83b9665dfeff2c0"),
    (567399060, 38, 0.0259 / 161, "ba1e63a4d4c0cbb9a81f21424713f963952954adf1fa9d869c432c94a46bd005"),
    (569469018, 44, 0.033 / 403, "a6a2968a347ee848794c35a4650fb59247cbc0ed06f7fdb5aeaa0b785ad3e68d"),
    (532571720, 42, 0.0139 / 127, "c66e4c9e1202f06a3c032008e388cdd06708aa59c61f76b8f0adc5a2bbd848cc"),
    (555060623, 34, 0.0294 / 320, "0d5558314173985b5fe2c1da08154df6d41d46afeb1082e82d0044fcd560c72f"),
    (534524026, 29, 0.027 / 209, "6547531b25f6614b2f3023228326daf16db35f2cf033d2a63b1234e8a216877b"),
    (532355382, 33, 0.0199 / 230, "0f0f0b36bb279079d3bb4f83187ea1560db9dc1f1396be079223e93dcc30941a"),
    (526950199, 37, 0.0186 / 218, "f9f0d941e565236dd1d41b7a64efc514edd429c18ff7deee7688d62913a610b0"),
]
TRAIN = 1536
DRAWS = 128


def load_cell(folder, entry):
    cell, sweep, area, digest = entry
    name = f"ephys_cell_{cell}_sweep_number_{sweep}.pkl"
    archive = folder / name
    if archive.exists():
        raw = archive.read_bytes()
    else:
        with urlopen(ARCHIVE.rsplit("/", 1)[0] + "/" + name, timeout=45) as response:
            raw = response.read()
    v, current, dt, on, off = decode_sweep(raw, digest)
    if not archive.exists():
        archive.write_bytes(raw)
    return v, current / area, dt, on, off


def bank(args):
    folder, entry = args
    v, current, dt, on, off = load_cell(folder, entry)
    mid = (off + on) // 2
    rng = np.random.default_rng([entry[0], 6501])
    theta = rng.uniform(LOW, HIGH, (TRAIN, len(LOW)))
    seeds = rng.integers(2**32, size=TRAIN)
    path = folder / f"bank-{entry[0]}.npz"
    if path.exists():
        with np.load(path) as f:
            if not np.array_equal(f["theta"], theta):
                raise ValueError("Simulation bank parameters differ")
            x = f["x"]
    else:
        x = early_batch((theta, seeds, current[: mid + 1], dt, v[0], on, mid))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, theta=theta, x=x)
        tmp.replace(path)
    obs = hh.summarize(v[: mid + 1], on, mid, dt)
    # Protocol descriptors are known before observing the held segment.
    protocol = [current[on:mid].mean(), v[0], dt, on * dt, (mid - on) * dt]
    return theta, x, obs, protocol


def replay_cell(args):
    folder, entry, proposals = args
    v, current, dt, on, off = load_cell(folder, entry)
    mid = (off + on) // 2
    early = stimulus_features(v, on, mid, dt)
    target = stimulus_features(v, mid, off, dt)
    seeds = np.random.default_rng([entry[0], 6502]).integers(2**32, size=DRAWS)
    methods = {"Persistence": np.repeat(early[None, :], DRAWS, axis=0)}
    for name, theta in proposals.items():
        methods[name] = np.stack(
            [
                stimulus_features(hh.simulate(p, s, current, dt, v[0]), mid, off, dt)
                for p, s in zip(theta, seeds)
            ]
        )
    np.savez_compressed(
        folder / f"replays-{entry[0]}.npz",
        **methods,
        noise=seeds,
        **{f"theta_{k}": a for k, a in proposals.items()},
    )
    return dict(
        cell=entry[0],
        sweep=entry[1],
        early=early.tolist(),
        late=target.tolist(),
        late_ms=(off - mid) * dt,
        current_pA=float(current[on] * entry[2] * 1e6),
        predictions={k: intervals(a) for k, a in methods.items()},
    )


def design(banks):
    """Stack the same seven summaries and known protocol descriptors for each cell."""
    params, features, observations, protocols = zip(*banks)
    protocol = np.asarray(protocols)
    protocol = protocol[:, np.ptp(protocol, axis=0) > 1e-7]
    x = np.concatenate(
        [np.column_stack((f, np.tile(p, (len(f), 1)))) for f, p in zip(features, protocol)]
    )
    context = np.column_stack((observations, protocol))
    return np.concatenate(params), x, context, protocol


def run(folder, workers):
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        banks = list(pool.map(bank, [(folder, entry) for entry in CELLS]))
    params, features, observations, _ = zip(*banks)
    all_params, x, context, _ = design(banks)
    theta = to_latent(torch.from_numpy(all_params), LOW, HIGH)
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(8), torch.ones(8)), 1)
    proposals = []
    for entry, t, features_i, obs in zip(CELLS, params, features, observations):
        rng = np.random.default_rng([entry[0], 6503])
        dist = np.linalg.norm((features_i - obs) / features_i.std(0).clip(1e-8), axis=1)
        near = np.argsort(dist)[:32]
        proposals.append(
            {"Prior": rng.uniform(LOW, HIGH, (DRAWS, 8)), "ABC-32": t[rng.choice(near, DRAWS)]}
        )
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, builder = builders()
        trainer = NPSE(prior=prior, vf_estimator=builder, show_progress_bars=False)
        trainer.append_simulations(theta, torch.tensor(x, dtype=torch.float32))
        net = trainer.train(training_batch_size=128, max_num_epochs=80, stop_after_epochs=15).eval()
        for group, draws in zip(proposals, sample(net, context, DRAWS, seed + 6504)):
            group[f"NPSE-{seed}"] = draws
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cells = list(pool.map(replay_cell, [(folder, entry, p) for entry, p in zip(CELLS, proposals)]))
    results = dict(
        training_per_protocol=TRAIN,
        draws=DRAWS,
        seeds=SEEDS,
        features=["count", "mean_mV", "sd_mV"],
        quantiles=[0.05, 0.5, 0.95],
        cells=cells,
    )
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/allen-cohort"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.run, args.workers)
