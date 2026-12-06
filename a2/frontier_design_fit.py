"""Train posterior estimators on multiple stimulus designs for each simulation."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .cross_current_data import cohort
from .cross_current_fit import ONE, ZERO, context
from .cross_current_sim import GRID
from .extended_models import fit_energy
from .frontier_data import ROOT, allen
from .frontier_inverse import bank
from .models import builders, fit_student, to_latent

ART = Path("artifacts/frontier")
FAMILIES = ("original", "new-training-designs")
SEED = 71


def designs(root, old):
    original = [c for c in cohort(old) if c["dev"]]
    inventory, _ = allen(root, arms=("train",), anchor_only=True)
    return (
        np.stack([c["x"][c["cal"]] / c["x"][-1] for c in original]),
        np.stack([c.amp[c.cal] / c.amp[-1] for c in inventory]),
    )


def grouped_views(n, views=4):
    perm = np.random.default_rng(709121).permutation(n)
    train, valid = np.split(perm, [int(0.9 * n)])
    return tuple(
        torch.from_numpy((group[:, None] * views + np.arange(views)).ravel())
        for group in (train, valid)
    )


def training_pairs(root, old):
    curves, unit = bank()
    n = len(unit)
    rng = np.random.default_rng(90831)
    families = designs(root, old)
    amp = np.stack([a[rng.integers(len(a), size=n)] for a in families for _ in range(2)], axis=1)
    pos = amp * (len(GRID) - 1)
    lower = np.minimum(pos.astype(int), len(GRID) - 2)
    row = np.arange(n)[:, None, None]
    counts = curves[row, lower] + (pos - lower) * (curves[row, lower + 1] - curves[row, lower])
    x = torch.from_numpy(context(amp.reshape(-1, 3), counts.reshape(-1, 3)))
    z = to_latent(torch.from_numpy(unit), ZERO, ONE).repeat_interleave(4, dim=0)
    return x, z, *grouped_views(n)


def fit_conditional(builder, x, z, train, valid, seed=SEED):
    torch.manual_seed(seed)
    net = builder(z[train], x[train])
    optimizer = torch.optim.Adam(net.parameters(), lr=7e-4)
    mini_batches = torch.Generator().manual_seed(19933)
    best = float("inf")
    saved = None
    for epoch in range(1, 61):
        net.train()
        for ids in train[torch.randperm(len(train), generator=mini_batches)].split(256):
            optimizer.zero_grad()
            net.loss(z[ids], condition=x[ids]).mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        # Common validation randomness across epochs, without perturbing training draws.
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(99723)
            net.eval()
            value = sum(
                float(net.loss(z[ix], condition=x[ix]).sum()) for ix in valid.split(256)
            ) / len(valid)
        if value < best:
            best, saved, best_epoch = value, deepcopy(net.state_dict()), epoch
    if saved is None:
        raise ValueError("Non-finite validation loss")
    net.load_state_dict(saved)
    return net.eval(), best_epoch


def fit(kind, root, old, out, seed=SEED):
    x, z, train, valid = training_pairs(root, old)
    flow, score = builders()
    model, epoch = fit_conditional(flow if kind == "flow" else score, x, z, train, valid, seed)
    payload = dict(
        ex_x=x[train[:32]],
        ex_z=z[train[:32]],
        state=model.state_dict(),
        epoch=epoch,
        train_parameters=len(train) // 4,
        valid_parameters=len(valid) // 4,
    )
    if kind == "diffusion":
        # Thin design views only for the expensive teacher endpoint targets.
        # The score teacher, MAF and both energy fits see every training view.
        g = torch.Generator().manual_seed(8173)
        train_sub = train[torch.randperm(len(train), generator=g)[:6144]]
        val_sub = valid[torch.randperm(len(valid), generator=g)[:768]]
        torch.manual_seed(seed + 1)
        student, _ = fit_student(model, x[train_sub], x[val_sub], 32, 48)
        for key, init in (("one-step", "Energy-warm"), ("scratch", "Energy-scratch")):
            net, best_epoch = fit_energy(init, student, x, z, train, valid, seed + 6506)
            payload[key] = net.state_dict()
            payload[key + "_epoch"] = best_epoch
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"balanced-{kind}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    print(kind, "trained", {k: v for k, v in payload.items() if "epoch" in k}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("flow", "diffusion"))
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=ART)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    torch.set_num_threads(1)
    fit(args.kind, args.run, args.design, args.out, args.seed)
