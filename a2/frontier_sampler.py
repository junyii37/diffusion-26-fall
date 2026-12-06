"""Fine-tune the deployed four-step sampler on count-space proper scoring and median error."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .frontier_curves import CurveLibrary
from .frontier_data import ROOT, allen
from .frontier_fit import make_rows, output_predictions
from .frontier_network import SEEDS, SetRegressor, draw, normalized, pack


def tune(rows, warm, seed, pretrained):
    x, mask, target = pack(rows, "none", True)
    x = normalized(x, warm["center"], warm["scale"])
    scale = torch.tensor([r["scale"] for r in rows], dtype=torch.float32)[:, None, None]
    torch.manual_seed(seed + 196)
    net = SetRegressor(x.shape[-1])
    if pretrained:
        net.load_state_dict(warm["state"])
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00045 if pretrained else 0.0015, weight_decay=0.001
    )
    # Scratch gets a larger end-to-end training budget to learn the same map.
    steps, draws, updates = 4, 8, 350 if pretrained else 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.0001)
    for _ in range(updates):
        idx = torch.randint(len(x), (24,))
        M = mask[idx]
        f = x[idx].repeat_interleave(draws, 0)
        m = M.repeat_interleave(draws, 0)
        noise = torch.randn((len(idx), draws // 2, M.size(1)))
        z = torch.cat([noise, -noise], dim=1).reshape(len(f), -1)
        for j in range(steps, 0, -1):
            t, tn = j / steps * math.pi / 2, (j - 1) / steps * math.pi / 2
            v = net(f, z, torch.full((len(z), 1), t), m)
            z = math.cos(tn - t) * z + math.sin(tn - t) * v
        values = (z.reshape(len(idx), draws, -1).clamp(-4.5, 4.5).sinh() * scale[idx]) / 5
        y = (target[idx].sinh() * scale[idx, :, 0]) / 5
        # Exact empirical CRPS for this finite ensemble (sorted-sample identity).
        ordered = values.sort(1).values
        coeff = (2 * torch.arange(1, draws + 1) - draws - 1).float()[None, :, None]
        crps = (values - y[:, None, :]).abs().mean(1) - (ordered * coeff).sum(1) / (draws**2)
        mid = 0.5 * (ordered[:, draws // 2 - 1] + ordered[:, draws // 2])
        loss = (((crps + (mid - y).abs()) * M).sum(1) / M.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        sched.step()
    return {**warm, "state": net.state_dict(), "kind": "diffusion", "steps": steps}


def run(root):
    cells, _ = allen(root)
    train = [c for c in cells if c.arm == "train"]
    lib = CurveLibrary(train)
    rows = make_rows(train, lib, root, False, True)
    dev = make_rows([c for c in cells if c.arm == "dev"], lib, root, False, True)
    preds, seed_errors = {}, {}
    for label, pretrained in (("four-step-implicit", False), ("four-step-diffusion", True)):
        runs = []
        for seed in SEEDS:
            warm = torch.load(
                root / "fits" / f"diffusion-none-{seed}.pt", weights_only=True, map_location="cpu"
            )
            state = tune(rows, warm, seed, pretrained)
            torch.save(state, root / "fits" / f"{label}-{seed}.pt")
            runs.append(draw(state, dev, steps=4))
        preds[label] = [np.median(np.stack(v), axis=0) for v in zip(*runs)]
        seed_errors[label] = [
            float(np.mean([np.mean(abs(r["truth"] - p)) for r, p in zip(dev, ps)])) for ps in runs
        ]
    output_predictions(root, "sampler", dev, preds, seed_errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.run)
