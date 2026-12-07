"""Fit one-to-three-observation posteriors and a fast HH firing-curve emulator."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .cross_current_sim import GRID
from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .frontier_inverse import bank
from .models import EndpointStudent, builders, fit_student

ART = Path("artifacts/closed-loop")
DOC = Path("docs/closed-loop")
RUN = Path("runs/closed-loop")
SEEDS = (71, 83, 97)


def context(amp, counts):
    amp, counts = np.atleast_2d(amp), np.atleast_2d(counts)
    if amp.shape != counts.shape or not 1 <= amp.shape[1] <= 3:
        raise ValueError("Expected one to three paired measurements")
    order = np.argsort(amp, axis=1)
    n, k = amp.shape
    out = np.zeros((n, 9), dtype=np.float32)
    out[:, :k] = np.take_along_axis(amp, order, 1)
    out[:, 3 : 3 + k] = np.log1p(np.take_along_axis(counts, order, 1))
    out[:, 6 : 6 + k] = 1
    return torch.from_numpy(out)


def group_split(n):
    return np.split(np.random.default_rng(8305).permutation(n), [int(0.9 * n)])


def data():
    curves, unit = bank()
    rng = np.random.default_rng(18722)
    n = len(unit)
    views = []
    for k in (1, 2, 3):
        # Mix measured grid locations with irregular experimental current sets.
        indices = np.argsort(rng.random((n, 12)), axis=1)[:, :k] + 1
        amps = indices / 12
        amps[n // 2 :] = rng.uniform(0.025, 1, (n - n // 2, k))
        pos = amps * 12
        lo = np.minimum(pos.astype(int), 11)
        row = np.arange(n)[:, None]
        counts = curves[row, lo] + (pos - lo) * (curves[row, lo + 1] - curves[row, lo])
        views.append(context(amps, counts))
    x = torch.stack(views, 1).reshape(-1, 9)
    z = (
        torch.special.ndtri(torch.from_numpy(unit).double().clamp(1e-10, 1 - 1e-10))
        .float()
        .repeat_interleave(3, dim=0)
    )
    tr, va = [torch.from_numpy((ids[:, None] * 3 + np.arange(3)).ravel()) for ids in group_split(n)]
    return x, z, tr, va


def forward_net():
    return nn.Sequential(
        nn.Linear(9, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, len(GRID))
    )


def fit_forward(folder):
    curves, unit = bank()
    tr, va = group_split(len(unit))
    torch.manual_seed(782)
    x = torch.tensor(unit, dtype=torch.float32) * 2 - 1
    y = torch.tensor(np.sqrt(curves), dtype=torch.float32)
    model = forward_net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    for epoch in range(300):
        for ids in torch.tensor(tr)[torch.randperm(len(tr))].split(256):
            opt.zero_grad()
            (model(x[ids]) - y[ids]).square().mean().backward()
            opt.step()
        with torch.no_grad():
            loss = (model(x[va]) - y[va]).square().mean().item()
        if loss < best:
            best, saved, best_epoch = loss, deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= 35:
            break
    model.load_state_dict(saved)
    with torch.no_grad():
        mae = (model(x[va]).clamp_min(0).square() - y[va].square()).abs().mean().item()
    torch.save(dict(state=saved, validation_mae=mae, best_epoch=best_epoch), folder / "forward.pt")
    print("held-parameter emulator MAE", mae, flush=True)


def fit_post(folder, seed):
    x, z, tr, va = data()
    flow, score = builders()
    states = {"x": x[tr[:48]], "z": z[tr[:48]]}
    for k, b in (("flow", flow), ("teacher", score)):
        m, e = fit_conditional(b, x, z, tr, va, seed)
        states[k], states[k + "-epoch"] = m.state_dict(), e
    g = torch.Generator().manual_seed(175)
    train_sub = tr[torch.randperm(len(tr), generator=g)[:7168]]
    valid_sub = va[torch.randperm(len(va), generator=g)[:768]]
    torch.manual_seed(seed + 1)
    student, _ = fit_student(m, x[train_sub], x[valid_sub], 32, 40)
    net, e = fit_energy("Energy-warm", student, x, z, tr, va, seed + 6506)
    states["one-step"], states["one-step-epoch"] = net.state_dict(), e
    tmp = folder / f"seed-{seed}.tmp"
    torch.save(states, tmp)
    tmp.replace(folder / f"seed-{seed}.pt")
    print(seed, {k: v for k, v in states.items() if k.endswith("epoch")}, flush=True)


def load(folder, seed):
    s = torch.load(folder / f"seed-{seed}.pt", weights_only=True, map_location="cpu")
    flow = builders()[0](s["z"], s["x"])
    flow.load_state_dict(s["flow"])
    student = EndpointStudent(s["x"], 9)
    student.load_state_dict(s["one-step"])
    forward = forward_net()
    forward.load_state_dict(
        torch.load(folder / "forward.pt", weights_only=True, map_location="cpu")["state"]
    )
    return {"one-step": student.eval(), "flow": flow.eval(), "forward": forward.eval()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("forward", "posterior"))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=71)
    cli.add_argument("--artifacts", type=Path, default=ART)
    a = cli.parse_args()
    torch.set_num_threads(1)
    a.artifacts.mkdir(exist_ok=True, parents=True)
    if a.kind == "forward":
        fit_forward(a.artifacts)
    else:
        fit_post(a.artifacts, a.seed)
