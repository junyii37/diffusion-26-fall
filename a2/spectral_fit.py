"""Shared per-waveform representation, set aggregation, direct and distilled posterior readouts."""

import argparse
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .active_data import ART, RUN, read
from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .models import EndpointStudent, builders, fit_student


def random_mask(n, rng, with_first=True):
    k = rng.integers(1, 10, n)
    ranks = rng.random((n, 8)).argsort(1).argsort(1)
    if with_first:
        return np.column_stack((np.ones(n, bool), ranks < k[:, None] - 1))
    mask = np.zeros((n, 9), bool)
    mask[np.arange(n), rng.integers(9, size=n)] = True
    return mask


class SweepEncoder(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("eye", torch.eye(9))
        self.phi = nn.Sequential(
            nn.Linear(center.size(1) + 9, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.compress = nn.Linear(64, 6)
        self.rho = nn.Sequential(
            nn.Linear(64 * 2 + 9 * 6 + 9, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU()
        )
        self.direct = nn.Linear(64, 6)
        self.single = nn.Linear(64, 1)

    def embed(self, f, actions=None):
        if actions is None:
            actions = torch.arange(9)
        x = ((f - self.center[actions]) / self.scale[actions]).clamp(-10, 10)
        return self.phi(torch.cat((x, self.eye[actions].expand(*x.shape[:-1], 9)), dim=-1))

    def aggregate(self, e, mask):
        count = mask.sum(1, keepdim=True).clamp_min(1)
        masked = e * mask[:, :, None]
        maximum = e.masked_fill(~mask[:, :, None], -1000).amax(1)
        summary = torch.cat(
            (
                masked.sum(1) / count,
                maximum,
                (self.compress(e) * mask[:, :, None]).flatten(1),
                mask.float(),
            ),
            1,
        )
        return self.rho(summary)


def fit_encoder():
    tr, va = (read(RUN, "spectral-" + s) for s in ("train", "valid"))
    f, v = (torch.from_numpy(d["f"]) for d in (tr, va))
    ty, vy = (
        torch.as_tensor(np.column_stack((d["label"], d["unit"][:, :5])), dtype=torch.float32)
        for d in (tr, va)
    )
    torch.manual_seed(1997)
    rng = np.random.default_rng(4237)
    net = SweepEncoder(f.mean(0), f.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.003)
    valid_masks = [torch.from_numpy(random_mask(len(v), rng)) for _ in range(4)]

    def objective(out, target):
        return F.binary_cross_entropy_with_logits(out[:, 0], target[:, 0]) + 2 * F.mse_loss(
            out[:, 1:].sigmoid(), target[:, 1:]
        )

    best = np.inf
    for epoch in range(1, 151):
        for ids in torch.randperm(len(f)).split(96):
            e = net.embed(f[ids])
            label = ty[ids]
            single = net.single(e).squeeze(2)
            loss = 0.2 * F.binary_cross_entropy_with_logits(single, label[:, :1].expand_as(single))
            for _ in range(2):
                mask = torch.from_numpy(random_mask(len(ids), rng))
                loss = loss + 0.5 * objective(net.direct(net.aggregate(e, mask)), label)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        with torch.no_grad():
            e = net.embed(v)
            val = np.mean(
                [float(objective(net.direct(net.aggregate(e, m)), vy)) for m in valid_masks]
            )
        if val < best:
            best, ep, state = val, epoch, deepcopy(net.state_dict())
        elif epoch - ep >= 18:
            break
    torch.save({"state": state, "epoch": ep}, ART / "spectral-encoder.pt")
    print("spectral encoder", ep, best, flush=True)


def load_encoder():
    st = torch.load(ART / "spectral-encoder.pt", weights_only=True)["state"]
    net = SweepEncoder(st["center"], st["scale"])
    net.load_state_dict(st)
    return net.eval()


@torch.inference_mode()
def views(net, split, seed):
    d = read(RUN, "spectral-" + split)
    rng = np.random.default_rng(seed)
    e = net.embed(torch.from_numpy(d["f"]))
    xs, us = [], []
    for _ in range(8):
        mask = torch.from_numpy(random_mask(len(e), rng))
        xs.append(net.aggregate(e, mask))
        us.append(np.column_stack((d["unit"][:, :5], (d["label"] + rng.random(len(e))) / 2)))
    return torch.cat(xs), torch.special.ndtri(torch.from_numpy(np.concatenate(us))).float()


def fit_diffusion():
    net = load_encoder()
    tx, tz = views(net, "train", 23623)
    vx, vz = views(net, "valid", 24205)
    x, z = torch.cat((tx, vx)), torch.cat((tz, vz))
    tr, va = torch.arange(len(tx)), torch.arange(len(tx), len(x))
    _, build = builders()
    teacher, ep = fit_conditional(build, x, z, tr, va, 71)
    torch.manual_seed(69437)
    raw, mse = fit_student(
        teacher, tx[torch.randperm(len(tx))[:4096]], vx[torch.randperm(len(vx))[:640]], 32, 32
    )
    model, se = fit_energy("Energy-warm", raw, x, z, tr, va, 6577)
    torch.save(
        {
            "student": model.state_dict(),
            "teacher": teacher.state_dict(),
            "x": tx[:8],
            "z": tz[:8],
            "epochs": [ep, se],
            "mse": mse,
        },
        ART / "spectral-posterior.pt",
    )
    print("spectral diffusion", ep, se, flush=True)


def load_diffusion():
    st = torch.load(ART / "spectral-posterior.pt", weights_only=True)
    m = EndpointStudent(st["x"], 6)
    m.load_state_dict(st["student"])
    return m.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("encoder", "diffusion"))
    a = p.parse_args()
    torch.set_num_threads(1)
    (fit_encoder if a.stage == "encoder" else fit_diffusion)()
