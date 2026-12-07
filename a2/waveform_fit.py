"""Fit the same variable-design posterior for every candidate second stimulus."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .models import EndpointStudent, builders, fit_student
from .waveform_data import ACTIONS, ART, RUN


def context(features, actions):
    """One row per cell, with -1 indicating only a first observation."""
    actions = np.broadcast_to(actions, (len(features),)).astype(int)
    if np.any((actions < -1) | (actions >= len(ACTIONS))):
        raise ValueError("Unknown second waveform")
    row = np.arange(len(features))
    second = features[row, actions + 1].copy()
    second[actions < 0] = 0
    levels = np.zeros((len(row), 2), dtype=np.float32)
    observed = actions >= 0
    levels[observed] = ACTIONS[actions[observed]] / 9
    return np.column_stack([features[:, 0], second, levels, observed]).astype(np.float32)


def views(data, seed):
    f, unit = data["features"], data["unit"]
    rng = np.random.default_rng(seed)
    # Four different pairs per cell plus its first-only view; balance across families in expectation.
    actions = rng.random((len(f), len(ACTIONS))).argsort(1)[:, :4]
    x = np.concatenate([context(f, a) for a in (-1, *actions.T)])
    z = np.tile(unit[:, :3], (5, 1))
    return torch.from_numpy(x), torch.special.ndtri(torch.from_numpy(z)).float()


def fit(root, art):
    torch.set_num_threads(1)
    with np.load(root / "train.npz") as tr, np.load(root / "validation.npz") as va:
        tx, tz = views(tr, 98271)
        vx, vz = views(va, 41327)
    x, z = torch.cat([tx, vx]), torch.cat([tz, vz])
    train = torch.arange(len(tx))
    valid = torch.arange(len(tx), len(x))
    _, score = builders()
    teacher, epoch = fit_conditional(score, x, z, train, valid, 71)
    torch.manual_seed(72)
    ids = torch.randperm(len(tx))[:6144]
    vi = torch.randperm(len(vx))[:768]
    raw, mse = fit_student(teacher, tx[ids], vx[vi], 32, 32)
    student, tuned_epoch = fit_energy("Energy-warm", raw, x, z, train, valid, 6577)
    art.mkdir(parents=True, exist_ok=True)
    path = art / "posterior.pt"
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "x": tx[:32],
            "z": tz[:32],
            "teacher_epoch": epoch,
            "student_epoch": tuned_epoch,
            "distillation_mse": mse,
        },
        temp,
    )
    temp.replace(path)
    print("Frozen teacher and student", epoch, tuned_epoch, mse, flush=True)


def load_student(art):
    state = torch.load(art / "posterior.pt", weights_only=True, map_location="cpu")
    model = EndpointStudent(state["x"], 3)
    model.load_state_dict(state["student"])
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    args = cli.parse_args()
    fit(args.run, args.art)
