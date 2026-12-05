"""Held-out, paired joint classifier test of frozen HH posteriors against the simulator."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

from . import hh
from .data import generate
from .models import load_models, transport, to_conductance
from .replication import SEEDS

METHODS = ("Prior", "NPE", "NPSE-1", "NPSE-4", "NPSE-32", "Student-1", "Randomized-labels",
           "Teacher-vs-student", "Teacher-vs-teacher")


@torch.no_grad()
def paired_draws(nets, contexts, method, seed):
    torch.manual_seed(seed)
    draws = []
    for x in torch.tensor(contexts, dtype=torch.float32).split(256):
        if method == "NPE":
            z = nets["flow"].sample((1,), condition=x)[0]
        else:
            noise = torch.randn(len(x), 2)
            if method == "Prior":
                z = noise
            elif method == "Student-1":
                z = nets["student"](noise, x)
            else:
                z = transport(nets["score"], noise, x, int(method.split("-")[1]))
        draws.append(to_conductance(z).numpy())
    return np.concatenate(draws)


def inputs(x, theta, center, spread):
    unit = (theta - hh.LOW) / (hh.HIGH - hh.LOW)
    residual = (unit - center) / spread
    return np.column_stack((x, unit, residual, np.abs(residual)))


def paired_accuracy(real_pred, model_pred):
    # 1 means "simulator". Each record has one real and one generated pair.
    contribution = (real_pred.astype(int) + 1 - model_pred.astype(int)) / 2
    wins, losses = int((contribution == 1).sum()), int((contribution == 0).sum())
    p = float(binomtest(wins, wins + losses, .5, alternative="greater").pvalue) if wins + losses else 1.
    return dict(records=len(contribution), accuracy=float(contribution.mean()), wins=wins, losses=losses,
                paired_p_upper=max(p, 1e-300))


def run_one(root, seed):
    path = root / "joint-check" / f"seed-{seed}"
    if not (path / "data.npz").exists():
        generate(path, 6144, 3072, seed + 30000)
    nets, ckpt = load_models(root / "replication" / f"seed-{seed}" / "full-8192")
    if ckpt["seed"] != seed or ckpt["observation"] != "full":
        raise ValueError("Expected frozen full-summary checkpoint")
    with np.load(path / "data.npz") as data:
        if int(data["seed"]) != seed+30000 or len(data["x_train"]) != 6144 or len(data["x_test"]) != 3072:
            raise ValueError("Unexpected joint-test bank")
        anchors = data["x_train"][:2048]
        unit_anchor = (data["theta_train"][:2048] - hh.LOW) / (hh.HIGH - hh.LOW)
        x = np.vstack((data["x_train"][2048:], data["x_test"]))
        truth = np.vstack((data["theta_train"][2048:], data["theta_test"]))
    n_fit = 4096
    # A disjoint simulator-only bank estimates conditional location and scale. These
    # features are identical functions of a candidate pair regardless of its label.
    scale = np.maximum(anchors.std(0), 1e-8)
    near = cKDTree(anchors / scale).query(x / scale, k=32)[1]
    center, spread = unit_anchor[near].mean(1), unit_anchor[near].std(1).clip(.02)
    real = inputs(x, truth, center, spread)
    metrics = {}
    for method in METHODS:
        source = {"Randomized-labels": "Student-1", "Teacher-vs-student": "Student-1",
                  "Teacher-vs-teacher": "NPSE-32"}.get(method, method)
        theta = paired_draws(nets, x, source, 40000 + seed)
        fake = inputs(x, theta, center, spread)
        natural, generated = real, fake
        if method.startswith("Teacher-vs"):
            reference = paired_draws(nets, x, "NPSE-32", 47000 + seed)
            natural = inputs(x, reference, center, spread)
        if method == "Randomized-labels":
            swap = np.random.default_rng(45000 + seed).random(len(real)) < .5
            natural, generated = np.where(swap[:, None], fake, real), np.where(swap[:, None], real, fake)
        clf = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=15, learning_rate=.08,
                                              min_samples_leaf=25, early_stopping=False, random_state=seed)
        train_rows = np.vstack((natural[:n_fit], generated[:n_fit]))
        clf.fit(train_rows, np.repeat([1, 0], n_fit))
        a, b = clf.predict(natural[n_fit:]), clf.predict(generated[n_fit:])
        common = x[n_fit:, 0] == 5
        metrics[method] = dict(all=paired_accuracy(a, b), five_spikes=paired_accuracy(a[common], b[common]),
                               other_counts=paired_accuracy(a[~common], b[~common]))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run_one(args.root, args.seed)
    target = args.root / "joint-check" / f"seed-{args.seed}" / "metrics.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
