"""Independent prior-predictive records with replayable current noise."""
from hashlib import file_digest
from pathlib import Path

import numpy as np

from . import hh


def condition(x, observation):
    """Select inputs to inference. Retain all seven features for predictive checks."""
    if observation == "spikes":
        return x[..., :1]
    if observation == "full":
        return x
    raise ValueError(f"Unknown observation: {observation}")


def data_digest(path):
    with (path / "data.npz").open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def generate(path: Path, train_size: int, test_size: int, seed: int):
    if train_size < 32 or test_size < 1:
        raise ValueError("Need at least 32 training and 1 held-out observations.")
    path.mkdir(parents=True, exist_ok=True)
    target = path / "data.npz"
    if target.exists():
        raise FileExistsError(f"{target} already exists. Choose a new run directory.")
    splits = np.random.SeedSequence(seed).spawn(2)
    arrays = {}
    for split, size, stream in zip(("train", "test"), (train_size, test_size), splits):
        rng = np.random.default_rng(stream)
        theta = rng.uniform(hh.LOW, hh.HIGH, (size, 2))
        seeds = rng.integers(0, 2**32, size=size, dtype=np.uint32)
        x = np.stack([hh.summarize(hh.simulate(p, s)) for p, s in zip(theta, seeds)])
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite features in {split}")
        arrays.update({f"theta_{split}": theta, f"x_{split}": x, f"noise_{split}": seeds})
    np.savez_compressed(target, **arrays, seed=seed, parameters=hh.PARAMETERS, features=hh.FEATURES)
