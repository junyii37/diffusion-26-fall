"""Multi-context training and a matched median/quantile/denoising comparison."""

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import torch

from .frontier_curves import CurveLibrary, design_features, predict_curves
from .frontier_data import ROOT, allen
from .frontier_fit import make_rows, output_predictions, train_trees, tree_predictions
from .frontier_network import SEEDS, SetRegressor, draw, normalized, pack


def augment(cells, lib, root):
    rows = make_rows(cells, lib, root, False, True)
    for c in cells:
        n = len(c.amp)
        # Use two neighbouring training designs per recording. Neither requires
        # simulated counts or assigning a response to an unlabelled stimulus.
        choices = [
            (j, k)
            for j in range(1, n - 2)
            for k in range(j + 1, n - 1)
            if (j, k) != tuple(c.cal[1:])
        ]
        choices.sort(key=lambda p: (abs(p[0] - c.cal[1]) + abs(p[1] - c.cal[2]), p))
        for j, k in choices[:2]:
            cal = np.array([0, j, k])
            held = np.setdiff1d(np.arange(n), cal)
            y = c.counts[cal]
            pred = predict_curves(lib, c.amp, cal, y, c.donor)
            feat = design_features(c.amp, cal, y, pred)
            rows.append(
                {
                    "key": c.key,
                    "group": c.donor,
                    "cal": cal,
                    "amp": c.amp,
                    "held": held,
                    "anchors": y,
                    "pred": pred,
                    "features": feat,
                    "scale": max(2.0, np.sqrt(y.max() + 1)),
                    "truth": c.counts[held],
                }
            )
    return rows


def fit_joint(rows, mode, seed, updates=1250):
    torch.manual_seed(seed)
    x, m, r = pack(rows, "none", True)
    vals = x[m.bool()]
    center = vals.median(0).values
    scale = (torch.quantile(vals, 0.9, dim=0) - torch.quantile(vals, 0.1, dim=0)).clamp_min(0.1)
    x = normalized(x, center, scale)
    count_scale = torch.tensor([z["scale"] for z in rows], dtype=torch.float32).unsqueeze(1)
    net = SetRegressor(x.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.00012)
    for _ in range(updates):
        ix = torch.randint(len(rows), (64,))
        X, M, Y = x[ix], m[ix], r[ix]
        shape = (len(ix), 1)
        clean = net(X, torch.zeros_like(Y), torch.full(shape, -math.pi / 2), M)
        err = (torch.sinh(clean.clamp(-5, 5)) - torch.sinh(Y)).abs() * count_scale[ix] / 5
        if mode == "quantile":
            q = 0.05 + 0.9 * torch.rand(shape)
            qpred = net(X, torch.zeros_like(Y), q * math.pi / 2, M)
            e = Y - qpred
            err = err + torch.maximum(q * e, (q - 1) * e)
        elif mode == "joint":
            t = torch.rand(shape) * (math.pi / 2)
            a, b, noise = torch.cos(t), torch.sin(t), torch.randn_like(Y)
            v = net(X, a * Y + b * noise, t, M)
            err = err + 0.5 * (v - (a * noise - b * Y)) ** 2
        elif mode != "point":
            raise ValueError(mode)
        loss = ((err * M).sum(1) / M.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        scheduler.step()
    return {
        "state": net.state_dict(),
        "dim": x.size(-1),
        "center": center,
        "scale": scale,
        "kind": mode,
        "seed": seed,
        "mechanism": "none",
        "updates": updates,
    }


@torch.no_grad()
def predict_joint(state, rows):
    x, m, _ = pack(rows, "none", False)
    net = SetRegressor(state["dim"])
    net.load_state_dict(state["state"])
    net.eval()
    x = normalized(x, state["center"], state["scale"])
    z = net(x, torch.zeros_like(m), torch.full((len(rows), 1), -math.pi / 2), m)
    point = [
        (
            r["pred"]["linear"][r["held"]]
            + r["scale"] * np.sinh(z[i, : len(r["held"])].clamp(-5, 5).numpy())
        ).clip(0)
        for i, r in enumerate(rows)
    ]
    if state["kind"] != "joint":
        return {state["kind"]: point}
    samples = draw(state, rows)
    return {
        "joint-location": point,
        "joint-samples": samples,
        "joint-combined": [0.5 * (p + s) for p, s in zip(point, samples)],
    }


def run(root=ROOT):
    cells, _ = allen(root)
    train = [c for c in cells if c.arm == "train"]
    lib = CurveLibrary(train)
    dev = make_rows([c for c in cells if c.arm == "dev"], lib, root, False, True)
    training = augment(train, lib, root)
    fits = root / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    trees = train_trees(training, "none")
    (fits / "aug-trees.pkl").write_bytes(pickle.dumps(trees, protocol=5))
    preds = {"aug-" + k: v for k, v in tree_predictions(trees, dev, "none").items()}
    seeds = {}
    for kind in ("point", "quantile", "joint"):
        runs = []
        for seed in SEEDS:
            state = fit_joint(training, kind, seed)
            torch.save(state, fits / f"aug-{kind}-{seed}.pt")
            runs.append(predict_joint(state, dev))
        for name in runs[0]:
            many = [a[name] for a in runs]
            preds["aug-" + name] = [np.median(np.stack(p), axis=0) for p in zip(*many)]
            seeds[name] = [
                float(np.mean([np.mean(abs(r["truth"] - p)) for r, p in zip(dev, ps)]))
                for ps in many
            ]
    output_predictions(root, "aug", dev, preds, seeds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.run)
