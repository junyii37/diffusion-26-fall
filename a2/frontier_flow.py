"""Matched nine-dimensional neural posterior flow control for held-current forecasts."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sbi.inference import NPE

from .cross_current_fit import context, synthetic_training_pairs
from .cross_current_sim import curve
from .frontier_data import ROOT, allen
from .frontier_proposals import N
from .models import builders

FLOW_CACHE = "flow16-s71-v1"


def train_flow(root):
    # Identical 6,144 synthetic pairs, parameter transform and network stopping budget as NPSE.
    x, z = synthetic_training_pairs(root, 71)
    flow_builder, _ = builders()
    torch.manual_seed(71)
    prior = torch.distributions.Independent(
        torch.distributions.Normal(torch.zeros(9), torch.ones(9)), 1
    )
    trainer = NPE(prior=prior, density_estimator=flow_builder, show_progress_bars=False)
    trainer.append_simulations(z, x)
    flow = trainer.train(training_batch_size=128, max_num_epochs=80, stop_after_epochs=16).eval()
    idx = trainer.train_indices[:32]
    return {"state": flow.state_dict(), "ex_z": z[idx], "ex_x": x[idx]}


@lru_cache(maxsize=1)
def load_flow(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    builder, _ = builders()
    model = builder(state["ex_z"], state["ex_x"])
    model.load_state_dict(state["state"])
    return model.eval()


@lru_cache(maxsize=1)
def replay_proposals(folder):
    path = folder / "frozen-flow-proposals.npz"
    if not path.exists():
        return {}
    with np.load(path) as z:
        if (
            hashlib.sha256((folder / "flow.pt").read_bytes()).hexdigest()
            != z["model_sha256"].item()
        ):
            raise ValueError("Frozen proposals belong to different flow weights")
        return dict(
            zip(
                z["records"], zip(z["currents"], z["anchors"], z["theta"], strict=True), strict=True
            )
        )


@torch.no_grad()
def simulate_flow(job):
    root, key, amp, cal, y = job
    path = root / FLOW_CACHE / f"{key}.npz"
    x = amp / amp[-1]
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["anchors"], y)
            np.testing.assert_array_equal(z["x"], x)
        return
    rng = np.random.default_rng([int(key), 71, 120431])
    sampling_seed = int(rng.integers(2**31))
    historical = replay_proposals(root / "fits").get(key)
    if historical is None:
        model = load_flow(root / "fits" / "flow.pt")
        # Constructing a network consumes random numbers on a worker's first call.
        torch.manual_seed(sampling_seed)
        z = model.sample((N,), condition=torch.tensor(context(x[cal], y))[None, :])[:, 0]
        theta = torch.special.ndtr(z.double()).numpy()
    else:
        frozen_x, frozen_y, theta = historical
        np.testing.assert_array_equal(frozen_x, x[cal])
        np.testing.assert_array_equal(frozen_y, y)
    rng.choice(64, N, replace=False)  # Align screening and replay noise with ABC and diffusion.
    common = rng.integers(2**32, size=len(x))
    independent = rng.integers(2**32, size=(N, len(x)))
    screen = np.stack([curve(p, x, common) for p in theta])
    replay = np.stack([curve(p, x, s) for p, s in zip(theta, independent)])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x=x, anchors=y, screen=screen, replay=replay, theta=theta)
    tmp.replace(path)


def run(root, cells, workers):
    (root / FLOW_CACHE).mkdir(parents=True, exist_ok=True)
    jobs = [(root, c.key, c.amp, c.cal, c.counts[c.cal]) for c in cells]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(simulate_flow, jobs):
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--bank", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    (args.run / "fits").mkdir(parents=True, exist_ok=True)
    flow_path = args.run / "fits" / "flow.pt"
    if not flow_path.exists():
        torch.save(train_flow(args.bank), flow_path)
    cells, _ = allen(args.run, arms=("dev",))
    run(args.run, cells, args.workers)
