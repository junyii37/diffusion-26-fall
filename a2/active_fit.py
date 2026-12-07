"""Matched student/teacher fits for phase features, five unknowns and streaming observations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .active_data import ART, CUTOFFS, RUN, read, view
from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .models import EndpointStudent, builders, fit_student
from .waveform_fit import context

KINDS = ("phase", "waveform", "timing", "transients", "prefix")


def prefix_context(first, index):
    idx = np.broadcast_to(index, len(first)).astype(int)
    return np.column_stack([first[np.arange(len(first)), idx], np.eye(len(CUTOFFS))[idx]]).astype(
        np.float32
    )


def build_views(data, kind, seed):
    u = data["unit"][:, :5]
    if kind == "prefix":
        parts = [prefix_context(data["early"][:, 0], i) for i in range(len(CUTOFFS))]
    else:
        f = view(data, kind)
        a = np.random.default_rng(seed).random((len(f), 8)).argsort(1)[:, :4]
        parts = [context(f, action) for action in (-1, *a.T)]
    return torch.tensor(np.concatenate(parts)), torch.special.ndtri(
        torch.tensor(np.tile(u, (len(parts), 1)))
    ).float()


def fit(kind, root, art, seed):
    torch.set_num_threads(1)
    x1, z1 = build_views(read(root, "train"), kind, 55232)
    x2, z2 = build_views(read(root, "valid"), kind, 55243)
    x, z = torch.cat([x1, x2]), torch.cat([z1, z2])
    tr, va = torch.arange(len(x1)), torch.arange(len(x1), len(x))
    _, builder = builders()
    teacher, epoch = fit_conditional(builder, x, z, tr, va, seed)
    torch.manual_seed(seed + 1)
    ti = torch.randperm(len(tr))[:4096]
    vi = torch.randperm(len(va))[:640]
    distilled, mse = fit_student(teacher, x1[ti], x2[vi], 32, 32)
    student, se = fit_energy("Energy-warm", distilled, x, z, tr, va, seed + 6506)
    state = {
        "teacher": teacher.state_dict(),
        "student": student.state_dict(),
        "x": x1[:32],
        "z": z1[:32],
        "teacher_epoch": epoch,
        "student_epoch": se,
        "distill_mse": mse,
    }
    if kind in ("phase", "transients"):
        scratch, ep = fit_energy("Energy-scratch", distilled, x, z, tr, va, seed + 6506)
        state.update(scratch=scratch.state_dict(), scratch_epoch=ep)
    art.mkdir(parents=True, exist_ok=True)
    path = art / f"{kind}-{seed}.pt"
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)
    print("fit", kind, seed, epoch, se, flush=True)


def load_student(art, kind="phase", key="student", seed=71):
    state = torch.load(art / f"{kind}-{seed}.pt", weights_only=True, map_location="cpu")
    model = EndpointStudent(state["x"], 5)
    model.load_state_dict(state[key])
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kinds", nargs="+", choices=KINDS)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--art", type=Path, default=ART)
    p.add_argument("--seed", type=int, default=71)
    a = p.parse_args()
    for kind in a.kinds:
        fit(kind, a.run, a.art, a.seed)
