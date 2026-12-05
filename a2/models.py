"""Conditional flow, score teacher and one-step endpoint student (CPU)."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sbi.inference import NPE, NPSE
from sbi.neural_nets import posterior_nn, posterior_score_nn
from torch import nn

from . import hh
from .data import condition, data_digest


def to_latent(theta, low=hh.LOW, high=hh.HIGH):
    # A uniform conductance prior becomes N(0,I) in these coordinates.
    u = (theta.double() - torch.tensor(low)) / torch.tensor(high - low)
    return torch.special.ndtri(u.clamp(1e-12, 1 - 1e-12)).float()


def to_conductance(z, low=hh.LOW, high=hh.HIGH):
    return torch.tensor(low) + torch.special.ndtr(z.double()) * torch.tensor(high - low)


def builders():
    flow = posterior_nn(model="maf", hidden_features=48, num_transforms=4)
    score = posterior_score_nn(model="mlp", sde_type="vp", hidden_features=64, num_layers=3)
    return flow, score


@torch.no_grad()
def transport(score, noise, x, steps):
    """Integrate the learned probability-flow ODE backwards with fixed-step Euler."""
    state = score.mean_base + score.std_base * noise
    times = score.solve_schedule(steps + 1)
    for start, end in zip(times[:-1], times[1:]):
        state = state + (end - start) * score.ode_fn(state, x, start)
    return state


class EndpointStudent(nn.Module):
    def __init__(self, train_x, latent_dim=2):
        super().__init__()
        self.register_buffer("center", train_x.mean(0))
        self.register_buffer("scale", train_x.std(0).clamp_min(1e-6))
        self.net = nn.Sequential(nn.Linear(train_x.size(1) + latent_dim, 96), nn.SiLU(),
                                 nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, latent_dim))

    def forward(self, noise, x):
        context = ((x - self.center) / self.scale).expand(len(noise), -1)
        return noise + self.net(torch.cat((noise, context), dim=-1))


def teacher_pairs(score, x, repeats, teacher_steps):
    context = x.repeat_interleave(repeats, dim=0)
    noise = torch.randn(len(context), *score.input_shape)
    targets = torch.cat([transport(score, z, c, teacher_steps)
                         for z, c in zip(noise.split(512), context.split(512))])
    return noise, context, targets


def fit_student(score, x_train, x_val, teacher_steps, epochs):
    student = EndpointStudent(x_train, score.input_shape[0])
    noise, context, targets = teacher_pairs(score, x_train, 8, teacher_steps)
    val_noise, val_x, val_targets = teacher_pairs(score, x_val, 8, teacher_steps)
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    best_loss, best_state = float("inf"), None
    for _ in range(epochs):
        for ids in torch.randperm(len(noise)).split(256):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(student(noise[ids], context[ids]), targets[ids])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(student(val_noise, val_x), val_targets).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, deepcopy(student.state_dict())
    if best_state is None:
        raise ValueError("Student validation did not produce a finite MSE")
    student.load_state_dict(best_state)
    return student.eval(), best_loss


def train(path: Path, epochs: int, teacher_steps: int, seed: int, observation="full"):
    with np.load(path / "data.npz") as data:
        z = to_latent(torch.from_numpy(data["theta_train"]))
        x = torch.from_numpy(condition(data["x_train"], observation)).float()
    flow_builder, score_builder = builders()
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1)
    trainers = {
        "flow": NPE(prior=prior, density_estimator=flow_builder, show_progress_bars=False),
        "score": NPSE(prior=prior, vf_estimator=score_builder, show_progress_bars=False),
    }
    fitted, elapsed = {}, {}
    for name, trainer in trainers.items():
        trainer.append_simulations(z, x)
        torch.manual_seed(seed)  # sbi chooses its validation indices on entry to train().
        start = perf_counter()
        net = trainer.train(training_batch_size=128, max_num_epochs=epochs,
                            stop_after_epochs=min(20, epochs), validation_fraction=0.1)
        elapsed[name] = perf_counter() - start
        fitted[name] = net.eval()
    flow_trainer, score_trainer = trainers.values()
    if not torch.equal(flow_trainer.train_indices, score_trainer.train_indices):
        raise RuntimeError("The two estimators used different training splits")
    indices, val_indices = score_trainer.train_indices, score_trainer.val_indices
    torch.manual_seed(seed + 1)
    start = perf_counter()
    student, val_mse = fit_student(fitted["score"], x[indices], x[val_indices], teacher_steps, epochs)
    elapsed["student_including_targets"] = perf_counter() - start
    fitted["student"] = student
    # Example rows initialize the sbi builders on reload. Learned buffers come from states.
    ids = indices[:32]
    checkpoint = dict(states={k: v.state_dict() for k, v in fitted.items()}, data_sha256=data_digest(path),
                      build_z=z[ids], build_x=x[ids], train_indices=indices,
                      val_indices=val_indices, teacher_steps=teacher_steps, seed=seed,
                      epochs_cap=epochs, training_seconds=elapsed, student_val_mse=val_mse,
                      observation=observation)
    pending = path / "models.tmp"
    torch.save(checkpoint, pending)
    pending.replace(path / "models.pt")


def load_models(path):
    ckpt = torch.load(path / "models.pt", weights_only=True, map_location="cpu")
    if ckpt["data_sha256"] != data_digest(path):
        raise ValueError("Checkpoint and dataset do not match. Train on this run's data first.")
    flow_builder, score_builder = builders()
    z, x = ckpt["build_z"], ckpt["build_x"]
    nets = {"flow": flow_builder(z, x), "score": score_builder(z, x), "student": EndpointStudent(x)}
    for name, net in nets.items():
        net.load_state_dict(ckpt["states"][name])
        net.eval()
    return nets, ckpt
