"""Conditional mixture density and a heteroscedastic regression-adjusted simulation bank."""

from copy import deepcopy
from math import log, pi

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri
from torch import nn
from torch.nn import functional as F


class NormalizedMLP(nn.Module):
    def __init__(self, x, outputs, width=96):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0).clamp_min(1e-4))
        self.net = nn.Sequential(
            nn.Linear(x.size(1), width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, outputs),
        )

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-12, 12))


class Mixture(NormalizedMLP):
    """Mixture of full-covariance Gaussians in probit prior coordinates."""

    def __init__(self, x, dim, components=5):
        self.dim = dim
        self.components = components
        self.size = dim * (dim + 1) // 2
        super().__init__(x, components * (1 + dim + self.size))
        row, col = torch.tril_indices(dim, dim)
        self.register_buffer("row", row)
        self.register_buffer("col", col)

    def distribution(self, x):
        out = self(x).reshape(len(x), self.components, -1)
        logits, means, vals = out[:, :, 0], out[:, :, 1 : self.dim + 1], out[:, :, self.dim + 1 :]
        chol = x.new_zeros((len(x), self.components, self.dim, self.dim))
        vals = torch.where(self.row == self.col, F.softplus(vals) + 0.025, vals)
        chol[:, :, self.row, self.col] = vals
        return logits, means, chol

    def loss(self, x, z):
        logits, mu, chol = self.distribution(x)
        diff = torch.linalg.solve_triangular(chol, (z[:, None] - mu).unsqueeze(-1), upper=False)
        logp = -0.5 * (diff.square().sum(dim=(-2, -1)) + self.dim * log(2 * pi))
        logp -= torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1)
        return -torch.logsumexp(logp + logits.log_softmax(1), dim=1).mean()

    @torch.inference_mode()
    def draws(self, features, n, seed):
        rng = torch.Generator().manual_seed(seed)
        batches = []
        for x in torch.as_tensor(features, dtype=torch.float32).split(256):
            logits, mu, chol = self.distribution(x)
            ix = logits.softmax(1).multinomial(n, replacement=True, generator=rng)
            row = torch.arange(len(x))[:, None]
            noise = torch.randn(len(x), n, self.dim, 1, generator=rng)
            z = mu[row, ix] + (chol[row, ix] @ noise).squeeze(-1)
            batches.append(torch.special.ndtr(z.double()).numpy())
        return np.concatenate(batches)


def optimize(model, train_x, train_y, valid_x, valid_y, loss, seed, epochs=75, batch=256):
    tx, vx = [torch.as_tensor(x, dtype=torch.float32) for x in (train_x, valid_x)]
    ty, vy = [torch.as_tensor(y, dtype=torch.float32) for y in (train_y, valid_y)]
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0003)
    best, snapshot, best_epoch = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(tx), generator=gen).split(batch):
            optimizer.zero_grad()
            loss(model, tx[ids], ty[ids]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = sum(
                float(loss(model, a, b)) * len(a)
                for a, b in zip(vx.split(512), vy.split(512), strict=True)
            ) / len(vx)
        if score < best:
            best, best_epoch, snapshot = score, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= 12:
            break
    if snapshot is None:
        raise ValueError("Non-finite validation loss")
    model.load_state_dict(snapshot)
    return model.eval(), best_epoch


def mixture_fit(x, u, vx, vu, seed=71):
    torch.manual_seed(seed)
    model = Mixture(torch.as_tensor(x, dtype=torch.float32), u.shape[1])
    return optimize(
        model,
        x,
        ndtri(np.clip(u, 1e-8, 1 - 1e-8)),
        vx,
        ndtri(np.clip(vu, 1e-8, 1 - 1e-8)),
        lambda m, a, b: m.loss(a, b),
        seed,
    )


class AdjustedBank:
    """Blum-François location-scale adjustment with paired multivariate empirical residuals."""

    def __init__(self, x, u, moments):
        self.x = np.asarray(x)
        self.scale = np.maximum(np.std(x, axis=0), 1e-5)
        self.tree = cKDTree(self.x / self.scale)
        self.moments = moments
        mu, sd = moments(x)
        self.resid = (ndtri(np.clip(u, 1e-8, 1 - 1e-8)) - mu) / sd

    def sample(self, x, n, seed, k=128):
        center, scale = self.moments(x)
        _, ids = self.tree.query(x / self.scale, k=min(k, len(self.x)), workers=1)
        draws = np.random.default_rng(seed).integers(ids.shape[1], size=(len(x), n))
        z = center[:, None] + scale[:, None] * self.resid[np.take_along_axis(ids, draws, axis=1)]
        return ndtr(z)


@torch.inference_mode()
def density_moments(model, features):
    avg, scale = [], []
    for x in torch.as_tensor(features, dtype=torch.float32).split(256):
        logits, mu, c = model.distribution(x)
        p = logits.softmax(1)[:, :, None]
        m = (p * mu).sum(1)
        var = (p * (c.square().sum(-1) + (mu - m[:, None]).square())).sum(1)
        avg.append(m.numpy())
        scale.append(var.sqrt().clamp_min(0.04).numpy())
    return np.concatenate(avg), np.concatenate(scale)


@torch.inference_mode()
def student_moments(model, features):
    # Common antithetic probes stabilize conditional moment estimates during transport.
    dim = model.net[-1].out_features
    half = torch.randn(32, dim, generator=torch.Generator().manual_seed(61131))
    noise = torch.cat((half, -half))
    avg, scale = [], []
    for x in torch.as_tensor(features, dtype=torch.float32).split(128):
        z = model(noise.repeat(len(x), 1), x.repeat_interleave(len(noise), dim=0)).reshape(
            len(x), len(noise), dim
        )
        avg.append(z.mean(1).numpy())
        scale.append(z.std(1).clamp_min(0.04).numpy())
    return np.concatenate(avg), np.concatenate(scale)
