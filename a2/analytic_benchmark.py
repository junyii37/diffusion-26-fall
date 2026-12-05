"""Exact bimodal posterior control for testing both sign branches at fixed x."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from . import consistency, hh
from .extended_evaluation import METHODS, Neighbors, samples
from .extended_models import fit, load
from .models import train
from .replication import SEEDS

SIGMA = 0.30
DRAWS = 256


def simulation(rng, size):
    z = rng.normal(size=(size, 2))
    signal = z.copy()
    signal[:, 0] *= rng.choice([-1, 1], size=size)
    obs = signal + rng.normal(scale=SIGMA, size=z.shape)
    return obs, hh.LOW + (hh.HIGH - hh.LOW) * ndtr(z)


def exact(x, noise, sign):
    mean = x[:, None, :] / (1 + SIGMA**2)
    mean = np.broadcast_to(mean, noise.shape).copy()
    mean[:, :, 0] *= sign
    return mean + SIGMA / np.sqrt(1 + SIGMA**2) * noise


def sliced_distance(z, reference, directions):
    a = np.sort(z @ directions, axis=1)
    b = np.sort(reference @ directions, axis=1)
    return np.abs(a - b).mean((1, 2))


def run(root, seed, consistency_only=False):
    work = root / "analytic"
    path = work / "replication" / f"seed-{seed}" / "full-8192"
    path.mkdir(parents=True, exist_ok=True)
    streams = np.random.SeedSequence([seed, 91201]).spawn(3)
    train_x, train_theta = simulation(np.random.default_rng(streams[0]), 8192)
    x, theta = simulation(np.random.default_rng(streams[1]), 384)
    if not (path / "data.npz").exists():
        np.savez_compressed(
            path / "data.npz",
            x_train=train_x,
            theta_train=train_theta,
            x_test=x,
            theta_test=theta,
            seed=seed,
        )
    with np.load(path / "data.npz") as d:
        if not all(
            np.array_equal(a, d[k])
            for k, a in (
                ("x_train", train_x),
                ("x_test", x),
                ("theta_train", train_theta),
                ("theta_test", theta),
            )
        ):
            raise ValueError("Unexpected analytic benchmark data")
    if not (path / "models.pt").exists():
        train(path, epochs=80, teacher_steps=32, seed=seed)
    out = work / "extension" / f"seed-{seed}"
    if not (out / "models.pt").exists():
        fit(work, seed)
    nets, ckpt, _ = load(work, seed)
    ids = ckpt["train_indices"].numpy()
    tree = Neighbors(train_x[ids], train_theta[ids])
    rng = np.random.default_rng(streams[2])
    shape = (len(x), DRAWS, 2)
    reference = exact(x, rng.normal(size=shape), rng.choice([-1, 1], shape[:2]))
    angles = np.arange(16) * np.pi / 16
    directions = np.asarray([np.cos(angles), np.sin(angles)])
    separated = np.abs(x[:, 0]) > 1.25
    # Chosen using x only, before sampling any method.
    example = int(np.argmin(np.abs(x[:, 0] - 1.5) + np.abs(x[:, 1])))
    plotdata = {"obs": x[example], "reference": reference[example]}
    truth_z = ndtri((theta - hh.LOW) / (hh.HIGH - hh.LOW))
    metrics = {}
    methods = consistency.NAMES if consistency_only else (*METHODS, "Exact-vs-exact")
    suffix = "-consistency" if consistency_only else ""
    if consistency_only:
        nets["consistency"], _ = consistency.fitted(work, seed, ckpt)
    for method in methods:
        rng = np.random.default_rng(seed + 91202)
        torch.manual_seed(seed + 91202)
        if method == "Exact-vs-exact":
            z = exact(x, rng.normal(size=shape), rng.choice([-1, 1], shape[:2]))
        else:
            t = np.concatenate(
                [samples(method, nets, tree, b, DRAWS, rng) for b in np.array_split(x, 48)]
            )
            z = ndtri(np.clip((t - hh.LOW) / (hh.HIGH - hh.LOW), 1e-12, 1 - 1e-12))
        distance = sliced_distance(z, reference, directions)
        positive_mass = (z[separated, :, 0] > 0).mean(1)
        # Exact zero-region probability conditional on x, analytic for either sign component.
        band = 0.35
        sd = SIGMA / np.sqrt(1 + SIGMA**2)
        mu = np.abs(x[separated, 0]) / (1 + SIGMA**2)
        central_prob = ndtr((band - mu) / sd) - ndtr((-band - mu) / sd)
        central_mass = (np.abs(z[separated, :, 0]) < band).mean(1)
        lo, hi = np.quantile(z, [0.05, 0.95], axis=1)
        cover = ((lo <= truth_z) & (truth_z <= hi)).mean(0)
        metrics[method] = dict(
            sliced_w1=float(distance.mean()),
            abs_mode_mass_error=float(np.abs(positive_mass - 0.5).mean()),
            gap_mass_error=float(np.abs(central_mass - central_prob).mean()),
            coverage90=cover.tolist(),
        )
        plotdata[method] = z[example]
    np.savez_compressed(out / f"example{suffix}.npz", **plotdata)
    (out / f"analytic{suffix}.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                sigma=SIGMA,
                records=len(x),
                draws=DRAWS,
                separated_records=int(separated.sum()),
                methods=metrics,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--consistency", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.root, args.seed, args.consistency)
