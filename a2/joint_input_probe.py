"""Repeat the held-out square-pulse prediction using all 128 posterior draws."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .joint_input_data import ART, DOC, HIGH, LOW, RUN, physical, probe
from .joint_input_eval import PROBES, bank, marginal, posterior
from .joint_input_fit import SEEDS, load
from .joint_input_report import contrast


def run(root, art, seed):
    train = bank(root / "train.npz")
    held = {k: v[:PROBES] for k, v in bank(root / "test.npz").items()}
    true_seeds = np.random.default_rng(72483).integers(2**31, size=PROBES)
    counts = np.array(
        [
            probe(cell[:3], int(s))
            for cell, s in zip(physical(held["unit"]), true_seeds, strict=True)
        ]
    )
    result = {"truth": counts}
    for name, p in posterior(load(art, seed), held, train, stress=False):
        if name in ("prior", "adjusted-abc", "flow", "one-step", "known-rates"):
            cells = LOW[:3] + (HIGH - LOW)[:3] * p[:, :, :3]
            seeds = np.random.default_rng(547073).integers(2**31, size=cells.shape[:2])
            result[name] = np.array(
                [
                    [probe(cell, int(s)) for cell, s in zip(row, ss, strict=True)]
                    for row, ss in zip(cells, seeds, strict=True)
                ]
            )
        if name == "flow":
            break
    np.savez_compressed(root / f"probe-all-{seed}.npz", **result)


def summary(root, doc):
    by_seed = [bank(root / f"probe-all-{s}.npz") for s in SEEDS]
    names = sorted(set(by_seed[0]) - {"truth"})
    arrays = {k: np.stack([r[k] for r in by_seed]) for k in ["truth", *names]}
    results = {}
    errors = {}
    for k in names:
        m = [marginal(r[k], r["truth"]) for r in by_seed]
        results[k] = {metric: float(np.mean([a[metric] for a in m])) for metric in m[0]}
        errors[k] = np.stack([a["ae"] for a in m])
    results["paired_MAE"] = {
        k: contrast(errors["one-step"], errors[k]) for k in names if k != "one-step"
    }
    doc.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(doc / "probe-all-counts.npz", **arrays)
    (doc / "probe-all.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "report"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=71)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.mode == "run":
        run(args.run, args.artifacts, args.seed)
    else:
        summary(args.run, args.doc)
