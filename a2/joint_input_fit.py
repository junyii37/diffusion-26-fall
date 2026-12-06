"""Fit and load conditional posterior models for the hidden-input experiment."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .joint_input_data import ART, RUN
from .models import EndpointStudent, builders, fit_student

SEEDS = (71, 83, 97)
STUDENTS = ("one-step", "scratch", "spikes-only", "blind-cell", "known-rates")


def input_view(data, name):
    if name == "spikes-only":
        return data["spikes"]
    if name == "known-rates":
        return np.column_stack([data["full"], data["unit"][:, 3:]]).astype(np.float32)
    return data["full"]


def fit(root, art, seed):
    torch.set_num_threads(1)
    with np.load(root / "train.npz") as t, np.load(root / "valid.npz") as v:
        views = {
            k: torch.from_numpy(np.concatenate([input_view(t, k), input_view(v, k)]))
            for k in ("full", "spikes-only", "known-rates")
        }
        unit = torch.tensor(np.concatenate([t["unit"], v["unit"]]))
        tr, va = torch.arange(len(t["unit"])), torch.arange(len(t["unit"]), len(unit))
    z = torch.special.ndtri(unit.clamp(1e-10, 1 - 1e-10)).float()
    x = views["full"]
    flow_builder, score_builder = builders()
    states = {"example_x": x[:32], "example_z": z[:32], "seed": seed}
    for name, builder in (("flow", flow_builder), ("teacher", score_builder)):
        model, epoch = fit_conditional(builder, x, z, tr, va, seed)
        states[name] = model.state_dict()
        states[name + "-epoch"] = epoch
        if name == "teacher":
            torch.manual_seed(seed + 1)
            distilled, _ = fit_student(model, x[tr], x[va], 32, 40)
    for name in STUDENTS:
        xx = views.get(name, x)
        target = z[:, :3] if name in ("known-rates", "blind-cell") else z
        mode = "Energy-warm" if name == "one-step" else "Energy-scratch"
        net, epoch = fit_energy(mode, distilled, xx, target, tr, va, seed + 6506)
        states[name] = net.state_dict()
        states[name + "-epoch"] = epoch
    art.mkdir(parents=True, exist_ok=True)
    target = art / f"joint-{seed}.pt"
    tmp = target.with_suffix(".tmp")
    torch.save(states, tmp)
    tmp.replace(target)
    print(seed, {k: v for k, v in states.items() if k.endswith("-epoch")}, flush=True)


def load(art, seed):
    state = torch.load(art / f"joint-{seed}.pt", map_location="cpu", weights_only=True)
    flow, score = builders()
    nets = {
        k: b(state["example_z"], state["example_x"])
        for k, b in (("flow", flow), ("teacher", score))
    }
    for k in STUDENTS:
        d = len(state[k]["center"])
        nets[k] = EndpointStudent(torch.zeros(2, d), 3 if k in ("blind-cell", "known-rates") else 7)
    for k, m in nets.items():
        m.load_state_dict(state[k])
        m.eval()
    return nets


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=71)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--artifacts", type=Path, default=ART)
    args = cli.parse_args()
    fit(args.run, args.artifacts, args.seed)
