"""Confirm a balanced two-objective waveform policy on independent cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .waveform_data import ART, DOC, NAMES, RUN
from .waveform_eval import action_scores, evaluate, fit_policy
from .waveform_fit import load_student


def combine(tables, scale):
    # Keep each unscaled component next to the primary balanced loss for interpretation.
    energy = tables["diffusion"][:, :, 0]
    logloss = tables["mechanism"][:, :, 0]
    accuracy = tables["mechanism"][:, :, 1]
    joint = (energy / scale[0] + logloss / scale[1]) / 2
    return np.stack([joint, energy, logloss, accuracy], axis=-1)


def run(mode, root, art, doc):
    torch.set_num_threads(1)
    net = load_student(art)
    with np.load(root / "train.npz") as z:
        train = dict(z)
    splits = (
        [("design", 5221)] if mode == "freeze" else [("joint-test", 37117), ("joint-repeat", 37123)]
    )
    for split, seed in splits:
        with np.load(root / f"{split}.npz") as z:
            data = dict(z)
        first = data["features"][:, 0]
        tables = action_scores(train, data, net, np.random.default_rng(seed))
        if mode == "freeze":
            scale = [tables[k][:, 0, 0].mean() for k in ("diffusion", "mechanism")]
            scores = combine(tables, scale)
            fit_policy(first, scores[:, 1:, 0], art / "joint-policy.npz")
            (art / "joint-scales.json").write_text(json.dumps(scale) + "\n")
            continue
        scale = json.loads((art / "joint-scales.json").read_text())
        scores = combine(tables, scale)
        with np.load(art / "joint-policy.npz") as policy:
            choice, summary = evaluate(first, scores, policy, np.random.default_rng(seed + 1))
        summary.update(
            actions_menu=NAMES,
            scale=scale,
            n=len(first),
            metrics=["relative joint loss", "energy", "log_loss", "accuracy"],
        )
        doc.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(doc / f"{split}-scores.npz", scores=scores, first=first, **choice)
        (doc / f"{split}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(split, summary["paired"]["adaptive-fixed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "evaluate"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--art", type=Path, default=ART)
    parser.add_argument("--doc", type=Path, default=DOC)
    args = parser.parse_args()
    run(args.mode, args.run, args.art, args.doc)
