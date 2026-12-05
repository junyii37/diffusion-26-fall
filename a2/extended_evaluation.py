"""Blind, paired posterior benchmark on simulators with known parameter draws."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import consistency, hh
from .data import generate
from .evaluation import replay
from .extended_models import STUDENTS, load
from .joint_check import inputs, paired_accuracy
from .models import to_conductance, to_latent, transport
from .replication import SEEDS

METHODS = (
    "Prior",
    "ABC-32",
    "ABC-128",
    "ABC-Reg128",
    "Gaussian",
    "MDN-5",
    "NPE",
    "FMPE-1",
    "FMPE-4",
    "FMPE-32",
    "NPSE-1",
    "NPSE-4",
    "NPSE-32",
    "Student-1",
    *STUDENTS,
)
DRAWS = 256


class Neighbors:
    def __init__(self, x, theta):
        self.scale = x.std(0).clip(1e-8)
        self.x = x / self.scale
        self.tree = cKDTree(self.x)
        self.theta = theta
        self.z = to_latent(torch.from_numpy(theta)).numpy()

    def sample(self, method, x, n, rng):
        k = 32 if method == "ABC-32" else 128
        target = x / self.scale
        _, ids = self.tree.query(target, k=k)
        selected = rng.integers(k, size=(len(x), n))
        rows = np.arange(len(x))[:, None]
        if method != "ABC-Reg128":
            return self.theta[ids[rows, selected]]
        # Local linear adjustment in unconstrained coordinates, with uniform kNN weights.
        delta = self.x[ids] - target[:, None, :]
        centered = delta - delta.mean(axis=1, keepdims=True)
        z = self.z[ids]
        gram = centered.swapaxes(1, 2) @ centered
        # Stabilize degenerate count columns using a fixed ridge.
        gram += 1e-3 * np.eye(gram.shape[-1])
        cross = centered.swapaxes(1, 2) @ (z - z.mean(axis=1, keepdims=True))
        slopes = np.linalg.solve(gram, cross)
        adjusted = z - delta @ slopes
        return to_conductance(torch.from_numpy(adjusted[rows, selected])).numpy()


@torch.no_grad()
def samples(method, nets, tree, x, n, rng):
    if method.startswith("ABC"):
        return tree.sample(method, x, n, rng)
    c = torch.as_tensor(x, dtype=torch.float32)
    if method in ("Gaussian", "MDN-5", "NPE"):
        net = nets["flow" if method == "NPE" else method]
        z = net.sample((n,), condition=c).transpose(0, 1)
    else:
        context = c.repeat_interleave(n, dim=0)
        noise = torch.randn(len(context), 2)
        if method == "Prior":
            output = noise
        elif method in consistency.NAMES:
            output = nets["consistency"].sample(noise, context, int(method.split("-")[1]))
        elif method in STUDENTS or method == "Student-1":
            net = nets["student" if method == "Student-1" else method]
            output = net(noise, context)
        else:
            family, steps = method.split("-")
            net = nets["score" if family == "NPSE" else "FMPE"]
            output = transport(net, noise, context, int(steps))
        z = output.reshape(len(x), n, 2)
    return to_conductance(z).numpy()


def paired_classifier(real, fake, split, seed, groups):
    clf = HistGradientBoostingClassifier(
        max_iter=160,
        max_leaf_nodes=15,
        learning_rate=0.08,
        min_samples_leaf=25,
        early_stopping=False,
        random_state=seed,
    )
    clf.fit(np.vstack((real[:split], fake[:split])), np.repeat([1, 0], split))
    a, b = clf.predict(real[split:]), clf.predict(fake[split:])
    return {k: paired_accuracy(a[mask], b[mask]) for k, mask in groups.items() if np.any(mask)}


def posterior_metrics(batch, theta, low=hh.LOW, high=hh.HIGH):
    unit = (batch - low) / (high - low)
    truth = (theta - low) / (high - low)
    attract = np.linalg.norm(unit - truth[:, None, :], axis=2).mean(1)
    a, b = np.split(unit, 2, axis=1)
    es = attract - 0.5 * np.linalg.norm(a - b, axis=2).mean(1)
    lo, hi = np.quantile(unit, [0.05, 0.95], axis=1)
    return es, ((lo <= truth) & (truth <= hi)), hi - lo, (unit.mean(1) - truth) ** 2


def run(root, seed, consistency_only=False):
    path = root / "extension" / f"seed-{seed}"
    holdout = path / "holdout"
    if not (holdout / "data.npz").exists():
        generate(holdout, 6144, 3072, seed + 87000)
    nets, ckpt, extra = load(root, seed)
    with np.load(root / "replication" / f"seed-{seed}" / "full-8192" / "data.npz") as d:
        ids = ckpt["train_indices"].numpy()
        tree = Neighbors(d["x_train"][ids], d["theta_train"][ids])
    with np.load(holdout / "data.npz") as d:
        if (int(d["seed"]), len(d["x_train"]), len(d["x_test"])) != (seed + 87000, 6144, 3072):
            raise ValueError("Unexpected holdout bank")
        anchors = d["x_train"][:2048]
        ref = (d["theta_train"][:2048] - hh.LOW) / (hh.HIGH - hh.LOW)
        x = np.vstack((d["x_train"][2048:], d["x_test"]))
        truth = np.vstack((d["theta_train"][2048:], d["theta_test"]))
    split = 4096
    scale = anchors.std(0).clip(1e-8)
    near = cKDTree(anchors / scale).query(x / scale, k=32)[1]
    center, spread = ref[near].mean(1), ref[near].std(1).clip(0.02)
    real = inputs(x, truth, center, spread)
    common = x[split:, 0] == 5
    groups = dict(all=np.ones(len(common), bool), five_spikes=common, other_counts=~common)
    # Subset is fixed by index before drawing. Paired observations, replay noise and training pool.
    selected = slice(split, split + 192)
    replay_seeds = np.random.default_rng(seed + 87002).integers(2**32, size=(192, 2))
    detailed, metrics = {}, {}
    methods = consistency.NAMES if consistency_only else METHODS
    suffix = "-consistency" if consistency_only else ""
    if consistency_only:
        nets["consistency"], extra["seconds"]["CMPE"] = consistency.fitted(root, seed, ckpt)
    for method in methods:
        rng = np.random.default_rng(seed + 87003)
        torch.manual_seed(seed + 87003)
        fake = np.concatenate(
            [samples(method, nets, tree, rows, 1, rng)[:, 0] for rows in np.array_split(x, 28)]
        )
        c2st = paired_classifier(real, inputs(x, fake, center, spread), split, seed, groups)
        torch.manual_seed(seed + 87004)
        rng = np.random.default_rng(seed + 87004)
        batch = np.concatenate(
            [samples(method, nets, tree, rows, DRAWS, rng) for rows in np.array_split(x[selected], 24)]
        )
        es, cover, width, sqerr = posterior_metrics(batch, truth[selected])
        pred, _ = replay(batch[:, :2], replay_seeds)
        diff = pred - x[selected, None, :]
        detailed[f"{method}_energy"] = es
        metrics[method] = dict(
            c2st=c2st,
            energy=float(es.mean()),
            coverage90=cover.mean(0).tolist(),
            width90=width.mean(0).tolist(),
            param_rmse=np.sqrt(sqerr.mean(0)).tolist(),
            ppc_count_mae=float(np.abs(diff[:, :, 0]).mean()),
            ppc_feature_rmse=float(np.sqrt(np.mean((diff / tree.scale) ** 2))),
        )
        print(seed, method, c2st["all"]["accuracy"], flush=True)
    np.savez_compressed(path / f"paired{suffix}.npz", **detailed)
    result = dict(
        seed=seed,
        training_sha256=ckpt["data_sha256"],
        test_records=len(common),
        draws=DRAWS,
        posterior_records=192,
        ppc_draws=2,
        fit_seconds=extra["seconds"],
        best_energy_epochs=extra["best_energy_epochs"],
        methods=metrics,
    )
    (path / f"metrics{suffix}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def timing(root, seed):
    nets, ckpt, _ = load(root, seed)
    with np.load(root / "replication" / f"seed-{seed}" / "full-8192" / "data.npz") as d:
        ids = ckpt["train_indices"].numpy()
        tree = Neighbors(d["x_train"][ids], d["theta_train"][ids])
    path = root / "extension" / f"seed-{seed}"
    with np.load(path / "holdout" / "data.npz") as d:
        x = d["x_test"][:64]
    nets["consistency"], _ = consistency.fitted(root, seed, ckpt)
    methods = (*METHODS, *consistency.NAMES)
    times = {k: [] for k in methods}
    rng = np.random.default_rng(seed + 87005)
    torch.manual_seed(seed + 87005)
    for method in methods:
        samples(method, nets, tree, x[:1], DRAWS, rng)
    for row in x:
        for method in rng.permutation(methods):
            start = perf_counter()
            samples(method, nets, tree, row[None, :], DRAWS, rng)
            times[method].append((perf_counter() - start) * 1000)
    (path / "timing.json").write_text(
        json.dumps({k: float(np.median(v)) for k, v in times.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument(
        "--consistency", action="store_true", help="Fit and evaluate the independent consistency baseline"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.timing:
            timing(args.root, args.seed)
        else:
            run(args.root, args.seed, args.consistency)
