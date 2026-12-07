"""Evaluate two-trial policies blind to the second response, against an optimized fixed action."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors

from .closed_loop_report import paired
from .closed_loop_synapse import individual_loss
from .extended_models import energy_loss
from .waveform_data import ACTIONS, ART, DOC, NAMES, RUN, STEPS
from .waveform_fit import context, load_student

METHODS = ("diffusion", "neighbors", "mechanism")
SCORE_NAMES = (
    "energy",
    "mae_na",
    "mae_k",
    "mae_leak",
    "coverage_na",
    "coverage_k",
    "coverage_leak",
)
CLASS_NAMES = ("log_loss", "accuracy", "brier")


def predictions(samples, truth):
    """Score draws in unit-prior coordinates; physical ranges are applied only when reporting."""
    energy = energy_loss(torch.from_numpy(samples), torch.from_numpy(truth)).numpy()
    lo, median, hi = np.quantile(samples, [0.05, 0.50, 0.95], axis=1)
    return np.column_stack([energy, abs(median - truth), (lo <= truth) & (truth <= hi)])


@torch.inference_mode()
def sample_student(net, x, noise):
    draws = []
    for xx, zz in zip(
        torch.from_numpy(x).split(96), torch.from_numpy(noise).split(96), strict=True
    ):
        latent = net(zz.flatten(0, 1), xx.repeat_interleave(zz.size(1), dim=0))
        draws.append(torch.special.ndtr(latent).reshape_as(zz).numpy())
    return np.concatenate(draws)


def action_scores(train, target, net, rng):
    """Outcome tables for evaluation and development. Selectors never receive these tables at test time."""
    train_f, test_f = train["features"], target["features"]
    truth = target["unit"][:, :3].astype(np.float32)
    # One noise bank per cell shared across all candidate waveforms.
    noise = rng.standard_normal((len(truth), 128, 3)).astype(np.float32)
    neighbor_draws = rng.integers(64, size=noise.shape[:2])
    scores = {method: [] for method in METHODS}
    for action in [-1, *range(len(ACTIONS))]:
        x = context(test_f, action)
        train_x = context(train_f, action)
        samples = sample_student(net, x, noise)
        scores["diffusion"].append(predictions(samples, truth))
        scale = train_x.std(axis=0).clip(1e-5)
        neighbors = NearestNeighbors(n_neighbors=64, algorithm="brute")
        neighbors.fit(train_x / scale)
        indices = neighbors.kneighbors(x / scale, return_distance=False)
        selected = np.take_along_axis(indices, neighbor_draws, axis=1)
        scores["neighbors"].append(
            predictions(train["unit"][selected, :3].astype(np.float32), truth)
        )
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=12,
            l2_regularization=3,
            random_state=628,
            early_stopping=False,
        )
        clf.fit(train_x, train["label"])
        p = clf.predict_proba(x)[:, 1]
        label = target["label"]
        scores["mechanism"].append(
            np.column_stack([individual_loss(p, label), (p >= 0.5) == label, (p - label) ** 2])
        )
    return {method: np.stack(table, axis=1) for method, table in scores.items()}


def fit_policy(first, losses, path):
    """Export numeric arrays only. Test-time application uses just the first voltage's features."""
    centered = losses - losses.mean(axis=1, keepdims=True)
    trees = ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=48, max_features=0.8, random_state=7211, n_jobs=1
    ).fit(first, centered)
    offsets = np.cumsum([0] + [tree.tree_.node_count for tree in trees.estimators_[:-1]])
    left, right, features, thresholds, values = [], [], [], [], []
    for tree, off in zip(trees.estimators_, offsets, strict=True):
        t = tree.tree_
        left.extend(np.where(t.children_left == -1, -1, t.children_left + off))
        right.extend(np.where(t.children_right == -1, -1, t.children_right + off))
        features.extend(t.feature)
        thresholds.extend(t.threshold)
        values.extend(t.value[:, :, 0])
    data = {
        "roots": offsets,
        "left": left,
        "right": right,
        "feature": features,
        "threshold": thresholds,
        "values": values,
        "fixed": losses.mean(0),
        "actions": ACTIONS,
    }
    np.savez_compressed(path, **data)
    with np.load(path) as saved:
        np.testing.assert_allclose(expected_losses(saved, first), trees.predict(first), atol=1e-8)


def expected_losses(policy, first):
    # Vectorize traversal over trees, with one column of node indices per tree.
    roots, left, right, feature, threshold, values = (
        policy[k] for k in ("roots", "left", "right", "feature", "threshold", "values")
    )
    first = np.atleast_2d(np.asarray(first, dtype=np.float32))
    if first.shape[1] != 44 or not np.isfinite(first).all():
        raise ValueError("Expected 44 finite first-trace features")
    nodes = np.tile(roots, (len(first), 1))
    rows = np.arange(len(first))[:, None]
    while True:
        active = left[nodes] >= 0
        if not active.any():
            return values[nodes].mean(axis=1)
        direction = first[rows, feature[nodes]] <= threshold[nodes]
        nodes = np.where(active, np.where(direction, left[nodes], right[nodes]), nodes)


def decisions(policy, first, rng):
    n = len(first)
    relative = expected_losses(policy, first)
    fixed = policy["fixed"]
    adaptive = relative.argmin(1)
    idx = rng.permutation(n)
    shuffled = np.empty(n, int)
    shuffled[idx] = adaptive[np.roll(idx, 1)]
    choices = {
        "fixed": np.full(n, np.argmin(fixed)),
        "adaptive": adaptive,
        "shuffled": shuffled,
        "random": rng.integers(len(ACTIONS), size=n),
        "fixed_step": np.full(n, STEPS[fixed[STEPS].argmin()]),
        "adaptive_step": STEPS[relative[:, STEPS].argmin(1)],
    }
    return choices


def evaluate(first, scores, policy, rng):
    choices = decisions(policy, first, rng)
    n = len(first)
    # Post-hoc lower bound on realized score, optimistic because it sees the truth and all second trials.
    choices["oracle"] = scores[:, 1:, 0].argmin(1)
    chosen = {k: scores[np.arange(n), a + 1] for k, a in choices.items()}
    chosen["first"] = scores[:, 0]
    pairs = [
        ("adaptive", "fixed"),
        ("adaptive", "shuffled"),
        ("adaptive", "first"),
        ("fixed", "first"),
        ("fixed", "fixed_step"),
        ("adaptive", "adaptive_step"),
    ]
    return choices, {
        "means": {k: s.mean(0).tolist() for k, s in chosen.items()},
        "paired": {f"{k}-{ref}": paired(chosen[k][:, 0] - chosen[ref][:, 0]) for k, ref in pairs},
        "actions": {k: np.bincount(a, minlength=len(ACTIONS)).tolist() for k, a in choices.items()},
        "fixed_action_scores": scores[:, 1:].mean(0).tolist(),
    }


def run(mode, root, art, doc):
    torch.set_num_threads(1)

    def read(name):
        with np.load(root / f"{name}.npz") as z:
            return dict(z)

    net, train = load_student(art), read("train")
    doc.mkdir(exist_ok=True, parents=True)
    for split, seed in (
        [("design", 5221)] if mode == "freeze" else [("test", 5227), ("repeat", 5231)]
    ):
        target = read(split)
        tables = action_scores(train, target, net, np.random.default_rng(seed))
        first = target["features"][:, 0]
        if mode == "freeze":
            for method in METHODS:
                fit_policy(first, tables[method][:, 1:, 0], art / f"{method}-policy.npz")
            continue
        summary = {
            "split": split,
            "n": len(first),
            "actions": NAMES,
            "posterior_metrics": SCORE_NAMES,
            "mechanism_metrics": CLASS_NAMES,
        }
        archive = {
            "first": first,
            "true_unit": target["unit"],
            "mechanism": target["label"],
            "seeds": target["seeds"],
        }
        for method in METHODS:
            with np.load(art / f"{method}-policy.npz") as policy:
                choice, summary[method] = evaluate(
                    first, tables[method], policy, np.random.default_rng(seed + 1)
                )
            archive[method] = tables[method]
            archive.update({f"{method}_{k}": v for k, v in choice.items()})
        (doc / f"{split}.json").write_text(json.dumps(summary, indent=2) + "\n")
        np.savez_compressed(doc / f"{split}-scores.npz", **archive)
        print(split, summary["diffusion"]["paired"]["adaptive-fixed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "evaluate"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    args = cli.parse_args()
    run(args.mode, args.run, args.art, args.doc)
