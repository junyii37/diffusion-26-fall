"""Shared-split flow matching, mixture density and energy-score posterior samplers."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sbi.inference import FMPE, NPE
from sbi.neural_nets import posterior_flow_nn, posterior_nn

from .data import data_digest
from .models import EndpointStudent, load_models, to_latent
from .replication import SEEDS

DENSITIES = ("Gaussian", "MDN-5", "FMPE")
STUDENTS = ("Energy-scratch", "Energy-warm", "Energy-anchor")
WEIGHT = 0.1


def builder(name):
    if name == "FMPE":
        return posterior_flow_nn(model="mlp", hidden_features=64, num_layers=3)
    return posterior_nn(model="mdn", hidden_features=48, num_components=1 if name == "Gaussian" else 5)


def energy_loss(samples, target):
    """Unbiased sample score; disjoint pairs give an unbiased repulsion term."""
    a, b = samples.chunk(2, dim=1)
    attraction = torch.linalg.vector_norm(samples - target[:, None], dim=-1).mean(dim=1)
    repulsion = torch.linalg.vector_norm(a - b, dim=-1).mean(dim=1)
    return attraction - 0.5 * repulsion


def energy_batch(net, anchor, context, truth, noise, weight):
    x = context.repeat_interleave(noise.size(1), dim=0)
    flat_noise = noise.flatten(0, 1)
    output = net(flat_noise, x).reshape_as(noise)
    loss = energy_loss(output, truth).mean()
    if weight:
        with torch.no_grad():
            ref = anchor(flat_noise, x).reshape_as(output)
        loss = loss + weight * (output - ref).square().mean()
    return loss


def fit_energy(kind, teacher_student, x, z, train, valid, seed, *, max_epochs=80, patience=15):
    torch.manual_seed(seed)
    net = EndpointStudent(x[train], z.size(1)) if kind == "Energy-scratch" else deepcopy(teacher_student)
    weight = WEIGHT if kind == "Energy-anchor" else 0.0
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4)
    # Common mini-batches/noise across all three arms, fixed validation Monte Carlo draws.
    torch.manual_seed(seed + 1)
    val_noise = torch.randn(len(valid), 32, z.size(1))
    best, state, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        for ids in train[torch.randperm(len(train))].split(256):
            noise = torch.randn(len(ids), 8, z.size(1))
            optimizer.zero_grad()
            energy_batch(net, teacher_student, x[ids], z[ids], noise, weight).backward()
            optimizer.step()
        with torch.no_grad():
            val = float(energy_batch(net, teacher_student, x[valid], z[valid], val_noise, 0.0))
        if val < best:
            best, state, best_epoch = val, deepcopy(net.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    if state is None:
        raise ValueError("Nonfinite validation energy")
    net.load_state_dict(state)
    return net.eval(), best_epoch


def fit(root, seed):
    path = root / "replication" / f"seed-{seed}" / "full-8192"
    old, ckpt = load_models(path)
    with np.load(path / "data.npz") as data:
        x = torch.from_numpy(data["x_train"]).float()
        z = to_latent(torch.from_numpy(data["theta_train"]))
    train, valid = ckpt["train_indices"], ckpt["val_indices"]
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1)
    states, seconds, epochs = {}, {}, {}
    for kind in DENSITIES + STUDENTS:
        torch.manual_seed(seed)
        start = perf_counter()
        if kind in DENSITIES:
            if kind == "FMPE":
                trainer = FMPE(prior=prior, vf_estimator=builder(kind), show_progress_bars=False)
            else:
                trainer = NPE(prior=prior, density_estimator=builder(kind), show_progress_bars=False)
            trainer.append_simulations(z, x)
            torch.manual_seed(seed)
            net = trainer.train(
                training_batch_size=128, validation_fraction=0.1, max_num_epochs=80, stop_after_epochs=20
            ).eval()
            if not torch.equal(trainer.train_indices, train) or not torch.equal(
                trainer.val_indices, valid
            ):
                raise ValueError("Baseline split differs from frozen teacher")
        else:
            net, epochs[kind] = fit_energy(kind, old["student"], x, z, train, valid, seed + 6506)
        seconds[kind] = perf_counter() - start
        states[kind] = net.state_dict()
        print(f"{seed} {kind} {seconds[kind]:.1f}s", flush=True)
    folder = root / "extension" / f"seed-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    pending = folder / "models.tmp"
    torch.save(
        dict(states=states, seconds=seconds, best_energy_epochs=epochs, data_sha256=data_digest(path)),
        pending,
    )
    pending.replace(folder / "models.pt")


def load(root, seed):
    path = root / "replication" / f"seed-{seed}" / "full-8192"
    nets, ckpt = load_models(path)
    fitted = torch.load(root / "extension" / f"seed-{seed}" / "models.pt", weights_only=True)
    if fitted["data_sha256"] != ckpt["data_sha256"]:
        raise ValueError("Extension checkpoint does not match the training bank")
    x, z = ckpt["build_x"], ckpt["build_z"]
    for kind, state in fitted["states"].items():
        net = builder(kind)(z, x) if kind in DENSITIES else EndpointStudent(x)
        net.load_state_dict(state)
        nets[kind] = net.eval()
    return nets, ckpt, fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.root, args.seed)
