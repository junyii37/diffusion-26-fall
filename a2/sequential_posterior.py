"""Posterior models for one to five adaptively observed waveforms with an explicit query mask."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .active_data import ART, RUN, read, view
from .active_observer import FULL
from .conditional_bench import Mixture, NormalizedMLP, mixture_fit, optimize
from .extended_models import fit_energy
from .frontier_design_fit import fit_conditional
from .models import EndpointStudent, builders, fit_student
from .waveform_eval import sample_student

MAX_PULSES = 5


def transform_fit(f):
    center = f.mean(0)
    scale = f.std(0).clip(1e-4)
    norm = ((f - center) / scale).reshape(-1, f.shape[-1]).clip(-8, 8)
    _, vec = np.linalg.eigh(norm.T @ norm / len(norm))
    return {"center": center, "scale": scale, "axes": vec[:, -14:].copy()}


def encode(f, state):
    z = ((f - state["center"]) / state["scale"]).clip(-8, 8)
    return np.concatenate(
        (z @ state["axes"], z[:, :, [2, 14, 15, 22, 34, 35, 42, 43]]), axis=2
    ).astype(np.float32)


def read_context(encoded, mask):
    if mask.shape != encoded.shape[:2] or not mask[:, 0].all():
        raise ValueError("Expected first response and one reveal flag per available waveform")
    # Unasked sweeps have identical representation for all possible outcomes.
    return np.column_stack(
        (np.where(mask[:, :, None], encoded, 0).reshape(len(mask), -1), mask)
    ).astype(np.float32)


def schedule_masks(n, k, rng):
    keys = rng.random((n, 8)).argsort(1)
    mask = np.zeros((n, 9), bool)
    mask[:, 0] = True
    mask[np.arange(n)[:, None], 1 + keys[:, : k - 1]] = True
    return mask


def inputs(d, f, seed):
    rng = np.random.default_rng(seed)
    n = len(f)
    xs, us = [], []
    for k in (1, 2, 2, 3, 3, 4, 4, 5, 5):
        xs.append(read_context(f, schedule_masks(n, k, rng)))
        # Uniform dequantization leaves the binary label exactly recoverable at u=1/2.
        us.append(np.column_stack((d["unit"][:, :5], (d["label"] + rng.random(n)) / 2)))
    return torch.from_numpy(np.concatenate(xs)), np.concatenate(us)


def fit(run, art):
    tr, va = (read(run, k) for k in ("train", "valid"))
    pca = transform_fit(view(tr, FULL))
    ft, fv = (encode(view(d, FULL), pca) for d in (tr, va))
    np.savez_compressed(
        art / "sequential-bank.npz", **pca, features=ft, unit=tr["unit"][:, :5], label=tr["label"]
    )
    tx, tu = inputs(tr, ft, 10187)
    vx, vu = inputs(va, fv, 10193)
    x = torch.cat((tx, vx))
    z = torch.special.ndtri(torch.from_numpy(np.concatenate((tu, vu)))).float()
    a, b = torch.arange(len(tx)), torch.arange(len(tx), len(x))
    _, builder = builders()
    teacher, ep = fit_conditional(builder, x, z, a, b, 71)
    torch.manual_seed(69437)
    raw, mse = fit_student(
        teacher, tx[torch.randperm(len(tx))[:4096]], vx[torch.randperm(len(vx))[:640]], 32, 32
    )
    student, se = fit_energy("Energy-warm", raw, x, z, a, b, 6577)
    mdn, me = mixture_fit(tx, tu, vx, vu, seed=71)
    torch.save(
        {
            "x": tx[:16],
            "z": z[:16],
            "student": student.state_dict(),
            "mdn": mdn.state_dict(),
            "teacher": teacher.state_dict(),
            "epochs": [ep, se, me],
            "distill_mse": mse,
        },
        art / "sequential.pt",
    )
    print("sequential posteriors", ep, se, me, flush=True)


class Observers:
    def __init__(self, art):
        with np.load(art / "sequential-bank.npz") as b:
            self.pca = {k: b[k] for k in ("center", "scale", "axes")}
            self.library = b["features"]
            self.unit = b["unit"]
            self.label = b["label"]
        self.trees = {}
        self.scales = self.library.std(0).clip(1e-4)
        state = torch.load(art / "sequential.pt", weights_only=True, map_location="cpu")
        self.student = EndpointStudent(state["x"], 6)
        self.student.load_state_dict(state["student"])
        self.student.eval()
        self.mdn = Mixture(state["x"], 6)
        self.mdn.load_state_dict(state["mdn"])
        self.mdn.eval()
        self.direct = None
        if (art / "sequential-direct.pt").exists():
            self.direct = NormalizedMLP(state["x"], 3)
            self.direct.load_state_dict(torch.load(art / "sequential-direct.pt", weights_only=True))
            self.direct.eval()

    def knn(self, f, mask):
        code = (mask * 2 ** np.arange(9)).sum(1)
        idx = np.empty((len(f), 64), int)
        for key in np.unique(code):
            rows = np.flatnonzero(code == key)
            cols = mask[rows[0]]
            if key not in self.trees:
                mat = (self.library[:, cols] / self.scales[cols]).reshape(len(self.library), -1)
                self.trees[key] = cKDTree(mat)
            obs = (f[rows][:, cols] / self.scales[cols]).reshape(len(rows), -1)
            idx[rows] = self.trees[key].query(obs, k=64)[1]
        return np.concatenate([self.unit[idx], self.label[idx, None]], axis=2)

    def estimates(self, kind, f, mask, noise, seed):
        if kind == "bank":
            draws = self.knn(f, mask)
        else:
            x = read_context(f, mask)
            if kind == "diffusion":
                draws = sample_student(self.student, x, noise)
            elif kind == "MDN5":
                draws = self.mdn.draws(x, noise.shape[1], seed)
            elif kind == "direct":
                with torch.inference_mode():
                    v = self.direct(torch.from_numpy(x))
                    p, mean, sd = v[:, 0].sigmoid(), v[:, 1].sigmoid(), v[:, 2].clamp(-5, 1).exp()
                    return torch.stack(
                        [p, 8000 + 16000 * mean, (1.28155 * 16000 * sd).clamp_min(300)], 1
                    ).numpy()
            else:
                raise ValueError(kind)
        lo, med, hi = np.quantile(draws[:, :, 4], [0.1, 0.5, 0.9], axis=1)
        # Physical area estimate and spread used for scale-adaptive conformal intervals.
        return np.column_stack(
            (
                (0.5 + (draws[:, :, 5] >= 0.5).sum(1)) / (1 + draws.shape[1]),
                8000 + 16000 * med,
                np.maximum(8000 * (hi - lo), 300),
            )
        )


def fit_direct(run, art):
    with np.load(art / "sequential-bank.npz") as s:
        pca = {k: s[k] for k in ("center", "scale", "axes")}
    pairs = []
    for split, seed in (("train", 10187), ("valid", 10193)):
        d = read(run, split)
        x, u = inputs(d, encode(view(d, FULL), pca), seed)
        pairs.append((x, np.column_stack((u[:, 5] >= 0.5, u[:, 4]))))
    a, y = pairs[0]
    b, v = pairs[1]
    torch.manual_seed(71)

    def loss(m, c, target):
        out = m(c)
        sd = out[:, 2].clamp(-5, 1)
        residual = (target[:, 1] - out[:, 1].sigmoid()) / sd.exp()
        return (
            torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], target[:, 0])
            + (0.5 * residual.square() + sd).mean()
        )

    net, _ = optimize(NormalizedMLP(a, 3), a, y, b, v, loss, 71)
    torch.save(net.state_dict(), art / "sequential-direct.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--art", type=Path, default=ART)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--direct", action="store_true")
    a = cli.parse_args()
    torch.set_num_threads(1)
    (fit_direct if a.direct else fit)(a.run, a.art)
