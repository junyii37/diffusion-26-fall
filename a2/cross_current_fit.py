"""Fit a conditional diffusion parameter sampler to synthetic firing-current curves."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sbi.inference import NPSE

from .cross_current_data import cohort
from .cross_current_sim import GRID
from .extended_models import fit_energy
from .models import EndpointStudent, builders, fit_student, to_latent

SEEDS = (71, 83, 97)
ZERO, ONE = np.zeros(9), np.ones(9)


def context(levels, counts):
    return np.concatenate((levels, np.log1p(counts)), axis=-1).astype(np.float32)


def synthetic_training_pairs(root, seed):
    cells = [c for c in cohort(root) if c["dev"]]
    design = np.array([c["x"][c["cal"]] / c["x"][-1] for c in cells])
    with np.load(root / "bank.npz") as bank:
        u, curves = bank["params"], bank["curves"]
    rng = np.random.default_rng(seed + 892)
    levels = design[rng.integers(len(design), size=len(u))]
    counts = np.array([np.interp(x, GRID, v) for x, v in zip(levels, curves)])
    x = torch.from_numpy(context(levels, counts))
    z = to_latent(torch.from_numpy(u), ZERO, ONE)
    return x, z


def fit(root, seed):
    x, z = synthetic_training_pairs(root, seed)
    torch.manual_seed(seed)
    _, builder = builders()
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(9), torch.ones(9)), 1)
    trainer = NPSE(prior=prior, vf_estimator=builder, show_progress_bars=False)
    trainer.append_simulations(z, x)
    score = trainer.train(training_batch_size=128, max_num_epochs=80, stop_after_epochs=16).eval()
    train, val = trainer.train_indices, trainer.val_indices
    torch.manual_seed(seed + 1)
    distilled, _ = fit_student(score, x[train], x[val], 32, 64)
    refined, best = fit_energy("Energy-warm", distilled, x, z, train, val, seed + 6506)
    target = root / f"posterior-{seed}.pt"
    pending = target.with_suffix(".tmp")
    torch.save(
        dict(
            student=refined.state_dict(),
            teacher=score.state_dict(),
            endpoint=distilled.state_dict(),
            example_x=x[train[:32]],
            example_z=z[train[:32]],
            seed=seed,
            best_epoch=best,
        ),
        pending,
    )
    pending.replace(target)


def get_sampler(root, seed):
    state = torch.load(root / f"posterior-{seed}.pt", weights_only=True, map_location="cpu")
    model = EndpointStudent(state["example_x"], 9)
    model.load_state_dict(state["student"])
    return model.eval()


@torch.no_grad()
def proposals(net, levels, y, n, seed):
    rng = torch.Generator().manual_seed(int(seed))
    x = torch.from_numpy(context(levels, y)).reshape(1, -1)
    pred = net(torch.randn(n, 9, generator=rng), x)
    return torch.special.ndtr(pred.double()).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.run, args.seed)
