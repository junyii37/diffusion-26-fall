"""A conditional diffusion on the joint residual curve and its matched point regressor."""

import math

import numpy as np
import torch
from torch import nn

from .frontier_curves import add_mechanism

SEEDS = (19, 47, 83)


class SetRegressor(nn.Module):
    def __init__(self, features, width=64):
        super().__init__()
        self.start = nn.Linear(features + 7, width)
        self.local = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.global_info = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.readout = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def forward(self, feat, noisy, time, mask):
        times = torch.cat(
            [torch.sin(time * f) for f in (1, 3, 6)] + [torch.cos(time * f) for f in (1, 3, 6)],
            dim=1,
        )
        times = times.unsqueeze(1).expand(-1, feat.size(1), -1)
        hidden = self.start(torch.cat([feat, noisy.unsqueeze(-1), times], dim=-1))
        hidden = hidden + self.local(hidden)
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        return self.readout(hidden + self.global_info(pooled).unsqueeze(1)).squeeze(-1)


def pack(rows, mechanism, with_truth):
    # Separate target access. Held responses are never required to assemble inference inputs.
    lengths = [len(r["held"]) for r in rows]
    n = max(lengths)
    arrays = [
        add_mechanism(r["features"], r["pred"], mechanism, r["anchors"])[r["held"]] for r in rows
    ]
    X = np.zeros((len(rows), n, arrays[0].shape[1]), np.float32)
    M = np.zeros((len(rows), n), np.float32)
    Z = np.zeros_like(M)
    for i, (r, x, k) in enumerate(zip(rows, arrays, lengths)):
        X[i, :k], M[i, :k] = x, 1
        if with_truth:
            base = r["pred"]["linear"][r["held"]]
            Z[i, :k] = np.arcsinh((r["truth"] - base) / r["scale"])
    return tuple(torch.from_numpy(v) for v in (X, M, Z))


def normalized(x, center, scale):
    return ((x - center) / scale).clamp(-10, 10)


def train_net(rows, mechanism, kind, seed, updates=850):
    torch.manual_seed(seed)
    data, mask, truth = pack(rows, mechanism, True)
    vals = data[mask.bool()]
    center = vals.median(0).values
    scale = (torch.quantile(vals, 0.9, dim=0) - torch.quantile(vals, 0.1, dim=0)).clamp_min(0.1)
    data = normalized(data, center, scale)
    net = SetRegressor(data.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.00015)
    count_scale = torch.tensor([r["scale"] for r in rows], dtype=torch.float32).unsqueeze(1)
    for _ in range(updates):
        ix = torch.randint(len(rows), (64,))
        m, r = mask[ix], truth[ix]
        if kind == "diffusion":
            time = torch.rand((len(ix), 1)) * (math.pi / 2)
            a, b = torch.cos(time), torch.sin(time)
            noise = torch.randn_like(r)
            z = a * r + b * noise
            v = net(data[ix], z, time, m)
            loss = (v - (a * noise - b * r)) ** 2
        elif kind == "median":
            v = net(data[ix], torch.zeros_like(r), torch.zeros((len(ix), 1)), m)
            loss = (torch.sinh(v.clamp(-5, 5)) - torch.sinh(r)).abs() * count_scale[ix] / 5
        else:
            raise ValueError(kind)
        loss = ((loss * m).sum(1) / m.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        scheduler.step()
    return {
        "state": net.state_dict(),
        "center": center,
        "scale": scale,
        "dim": data.size(-1),
        "kind": kind,
        "mechanism": mechanism,
        "seed": seed,
        "updates": updates,
    }


@torch.no_grad()
def draw(state, rows, samples=48, steps=16, return_samples=False):
    feat, mask, _ = pack(rows, state["mechanism"], False)
    feat = normalized(feat, state["center"], state["scale"])
    net = SetRegressor(state["dim"])
    net.load_state_dict(state["state"])
    net.eval()
    # Antithetic initial noise, keyed by specimen, makes forecasts invariant to batch composition.
    forecasts = []
    for start in range(0, len(rows), 16):
        f, m = feat[start : start + 16], mask[start : start + 16]
        subset = rows[start : start + 16]
        if state["kind"] == "median":
            z = net(f, torch.zeros_like(m), torch.zeros((len(subset), 1)), m)
        else:
            if samples % 2:
                raise ValueError("Expected an even number of antithetic draws")
            z = torch.zeros((len(subset), samples, m.size(1)))
            for i, r in enumerate(subset):
                generator = torch.Generator().manual_seed(
                    (int(r["key"]) + state["seed"]) % (2**63 - 1)
                )
                k = len(r["held"])
                noise = torch.randn((samples // 2, k), generator=generator)
                z[i, :, :k] = torch.cat([noise, -noise])
            z = z.flatten(0, 1)
            f, m = f.repeat_interleave(samples, 0), m.repeat_interleave(samples, 0)
            for j in range(steps, 0, -1):
                t, tn = j / steps * math.pi / 2, (j - 1) / steps * math.pi / 2
                v = net(f, z, torch.full((len(z), 1), t), m)
                clean = math.cos(t) * z - math.sin(t) * v
                eps = math.sin(t) * z + math.cos(t) * v
                z = math.cos(tn) * clean + math.sin(tn) * eps
            z = z.reshape(len(subset), samples, -1)
            if not return_samples:
                z = z.quantile(0.5, dim=1)
        for i, r in enumerate(subset):
            v = np.sinh(z[i, ..., : len(r["held"])].clamp(-5, 5).numpy()) * r["scale"]
            forecasts.append((r["pred"]["linear"][r["held"]] + v).clip(0))
    return forecasts
