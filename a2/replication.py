"""Reproduce the paired budget and observation comparisons for one simulation seed."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import generate
from .evaluation import evaluate
from .models import train

SMALL, LARGE, TEST = 2048, 8192, 192
SEEDS = (71, 83, 97)
ARMS = (("full-2048", SMALL, "full"), ("full-8192", LARGE, "full"),
        ("spikes-8192", LARGE, "spikes"))


def run(root, seed):
    torch.set_num_threads(1)
    folder = root / f"seed-{seed}"
    master = folder / "full-8192"
    if not (master / "data.npz").exists():
        generate(master, LARGE, TEST, seed)
    with np.load(master / "data.npz") as source:
        if (int(source["seed"]), len(source["x_train"]), len(source["x_test"])) != (seed, LARGE, TEST):
            raise ValueError(f"Unexpected source data in {master}")
        for arm, size, observation in ARMS:
            path = folder / arm
            if path != master:
                path.mkdir(parents=True, exist_ok=True)
                # Nested budgets share simulations, including their current noise.
                # Every arm uses the same test records and all seven PPC targets.
                arrays = {k: source[k][:size] if k.endswith("_train") else source[k]
                          for k in source.files}
                np.savez_compressed(path / "data.npz", **arrays)
            print(f"Fitting {seed} / {arm}", flush=True)
            train(path, epochs=80, teacher_steps=32, seed=seed, observation=observation)
            evaluate(path, n=256, ppc_n=4, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.root, args.seed)
