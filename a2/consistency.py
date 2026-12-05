"""Conditional consistency training following Schmitt et al., equations 7–9."""

import math
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .extended_models import energy_loss
from .models import to_latent

MIN, MAX, DATA_SCALE, RHO = 0.002, 10.0, 1.0, 7.0
NAMES = ("CMPE-1", "CMPE-4")


class ConsistencyNet(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0).clamp_min(1e-6))
        self.net = nn.Sequential(
            nn.Linear(x.size(1) + 3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2)
        )

    def forward(self, state, x, sigma):
        delta = sigma - MIN
        skip = DATA_SCALE**2 / (delta.square() + DATA_SCALE**2)
        out = DATA_SCALE * delta / (DATA_SCALE**2 + sigma.square()).sqrt()
        features = torch.cat(
            (
                state / (sigma.square() + DATA_SCALE**2).sqrt(),
                (x - self.center) / self.scale,
                sigma.log() / 4,
            ),
            dim=1,
        )
        return skip * state + out * self.net(features)

    def sample(self, noise, x, steps):
        state = noise * MAX
        schedule = torch.linspace(MAX ** (1 / RHO), MIN ** (1 / RHO), steps + 1) ** RHO
        for idx, value in enumerate(schedule[:-1]):
            if idx:
                state = state + (value.square() - MIN**2).clamp_min(0).sqrt() * torch.randn_like(noise)
            sigma = value.expand(len(x), 1)
            state = self(state, x, sigma)
        return state


def fitted(root, seed, ckpt):
    folder = root / "extension" / f"seed-{seed}"
    source = root / "replication" / f"seed-{seed}" / "full-8192" / "data.npz"
    with np.load(source) as data:
        x = torch.from_numpy(data["x_train"]).float()
        z = to_latent(torch.from_numpy(data["theta_train"]))
    train, val = ckpt["train_indices"], ckpt["val_indices"]
    torch.manual_seed(seed + 9100)
    net = ConsistencyNet(x[train])
    path = folder / "consistency.pt"
    if path.exists():
        result = torch.load(path, weights_only=True)
        if result["data_sha256"] != ckpt["data_sha256"]:
            raise ValueError("Consistency checkpoint does not match dataset")
        net.load_state_dict(result["state"])
        return net.eval(), result["seconds"]
    start = perf_counter()
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4)
    valid_noise = torch.randn(len(val) * 16, 2)
    best, result = float("inf"), {}
    for epoch in range(160):
        intervals = min(80, 10 * 2 ** (epoch // 40))
        grid = torch.linspace(MIN ** (1 / RHO), MAX ** (1 / RHO), intervals + 1) ** RHO
        cdf = torch.special.ndtr((grid.log() + 1.1) / 2.0)
        for ids in train[torch.randperm(len(train))].split(256):
            i = torch.multinomial(torch.diff(cdf), len(ids), replacement=True)
            lo, hi = grid[i, None], grid[i + 1, None]
            noise = torch.randn(len(ids), 2)
            with torch.no_grad():
                target = net(z[ids] + lo * noise, x[ids], lo)
            y = net(z[ids] + hi * noise, x[ids], hi)
            c = 0.00054 * math.sqrt(2)
            loss = (((y - target).square().sum(1) + c * c).sqrt() - c) / (hi - lo).flatten()
            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
        with torch.no_grad():
            y = net.sample(valid_noise, x[val].repeat_interleave(16, 0), 1).reshape(len(val), 16, 2)
            score = float(energy_loss(y, z[val]).mean())
        if score < best:
            best = score
            result = dict(
                state={k: v.detach().clone() for k, v in net.state_dict().items()},
                best_epoch=epoch + 1,
                val_energy=score,
            )
    result.update(data_sha256=ckpt["data_sha256"], seconds=perf_counter() - start)
    net.load_state_dict(result["state"])
    pending = path.with_suffix(".tmp")
    torch.save(result, pending)
    pending.replace(path)
    return net.eval(), result["seconds"]
