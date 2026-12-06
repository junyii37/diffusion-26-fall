"""Evaluate balanced conditional posteriors on independently simulated HH parameters."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr, ndtri

from .cross_current_audit import audit_curve, draw
from .cross_current_fit import context, get_sampler
from .cross_current_score import write_json
from .frontier_data import DOCS, ROOT
from .frontier_design_fit import ART, FAMILIES, designs
from .frontier_inverse import bank, interpolation
from .frontier_proposals import FROZEN
from .models import EndpointStudent, builders

DRAWS = 128
POOLS = {
    "diffusion-mixture": ("ABC", "adjusted-ABC", "MAF", "one-step"),
    "control-mixture": ("ABC", "adjusted-ABC", "MAF", "scratch"),
}
SETTINGS = {"calibration": (734912, 256), "confirm": (665421, 512)}


def truth_data(root, old, part, workers):
    return simulate_truths(root, old, *SETTINGS[part], workers)


def simulate_truths(root, old, seed, n, workers):
    rng = np.random.default_rng(seed)
    cohorts = {}
    for label, family in zip(FAMILIES, designs(root, old), strict=True):
        truth = rng.random((n, 9))
        amp = family[rng.integers(len(family), size=n)]
        noise = rng.integers(2**32, size=n)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            counts = np.stack(list(pool.map(audit_curve, zip(truth, amp, noise), chunksize=8)))
        cohorts[label] = (truth, amp, counts)
    return cohorts


def abc_posteriors(amp, target, points, latent, rng, draws=DRAWS):
    residual = interpolation(amp) - target
    distance = np.abs(residual).mean(axis=1)
    ids = np.argsort(distance, kind="stable")[:128]
    naive = points[rng.choice(ids[:64], size=draws, replace=True)]
    distance = distance[ids]
    weight = (1 - (distance / max(distance[-1] + 1e-7, 1e-6)) ** 2).clip(min=0)
    weight /= weight.sum()
    dx = residual[ids]
    center = np.average(dx, axis=0, weights=weight)
    scale = np.sqrt(np.average((dx - center) ** 2, axis=0, weights=weight)).clip(min=1.0)
    standardized = (dx - center) / scale
    gram = (standardized.T * weight) @ standardized
    slopes = np.linalg.solve(
        gram + 0.015 * np.eye(dx.shape[1]), (standardized.T * weight) @ latent[ids]
    )
    adjusted = ndtr(latent[ids] - (dx / scale) @ slopes)
    return naive, adjusted[rng.choice(len(ids), size=draws, p=weight)]


def frozen_models(art):
    flow_state = torch.load(art / "balanced-flow.pt", weights_only=True, map_location="cpu")
    builder, _ = builders()
    flow = builder(flow_state["ex_z"], flow_state["ex_x"])
    flow.load_state_dict(flow_state["state"])
    diffusion = torch.load(art / "balanced-diffusion.pt", weights_only=True, map_location="cpu")
    nets = {"old-one-step": get_sampler(FROZEN, 71)}
    for name in ("scratch", "one-step"):
        net = EndpointStudent(diffusion["ex_x"], 9)
        net.load_state_dict(diffusion[name])
        nets[name] = net.eval()
    return nets, flow.eval()


@torch.no_grad()
def samples(models, amps, counts, seed_offset=0):
    nets, flow = models
    x = context(amps, counts)
    pred = draw(nets, x, 10833 + seed_offset)
    torch.manual_seed(74591 + seed_offset)
    draws = [
        flow.sample((DRAWS,), condition=c).double().transpose(0, 1)
        for c in torch.tensor(x).split(64)
    ]
    pred["MAF"] = torch.special.ndtr(torch.cat(draws, dim=0)).numpy()
    _, points = bank()
    latent = ndtri(np.clip(points, 1e-12, 1 - 1e-12))
    rng = np.random.default_rng(69813 + seed_offset)
    pairs = [abc_posteriors(a, y, points, latent, rng) for a, y in zip(amps, counts, strict=True)]
    pred["ABC"], pred["adjusted-ABC"] = (np.stack(v) for v in zip(*pairs, strict=True))
    return pred


def energy(pred, truth):
    accuracy = np.linalg.norm(pred - truth[:, None, :], axis=2).mean(axis=1)
    dispersion = np.array([pdist(p).mean() for p in pred])
    return accuracy - 0.5 * dispersion


def score_weights(records, names):
    # Expected energy of a linear pool is quadratic in its mixture weights.
    a = np.zeros(len(names))
    d = np.zeros((len(names), len(names)))
    for truth, pred in records:
        for i, k in enumerate(names):
            a[i] += np.linalg.norm(pred[k] - truth[:, None, :], axis=2).mean()
            for j in range(i + 1):
                other = pred[names[j]]
                if i == j:
                    val = np.mean([pdist(p).mean() for p in other])
                else:
                    val = np.mean([cdist(p, q).mean() for p, q in zip(pred[k], other, strict=True)])
                d[i, j] += val
                if i != j:
                    d[j, i] += val
    a /= len(records)
    d /= len(records)
    k = len(names)
    res = minimize(
        lambda w: a @ w - 0.5 * w @ d @ w,
        np.full(k, 1 / k),
        jac=lambda w: a - d @ w,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not res.success:
        raise ValueError(res.message)
    w = np.maximum(res.x, 0)
    return dict(zip(names, (w / w.sum()).tolist(), strict=True))


def mixture(pred, weights, rng_seed):
    names = list(weights)
    cdf = np.cumsum([weights[k] for k in names])
    cdf[-1] = 1.0
    # Each member supplies iid draws. Choose its draw at the same sample position.
    shape = pred[names[0]].shape[:2]
    choose = np.searchsorted(cdf, np.random.default_rng(rng_seed).random(shape), side="right")
    out = np.empty_like(pred[names[0]])
    for i, name in enumerate(names):
        mask = choose == i
        out[mask] = pred[name][mask]
    return out


def hashes(art):
    return {
        k: hashlib.sha256((art / k).read_bytes()).hexdigest()
        for k in ("balanced-diffusion.pt", "balanced-flow.pt")
    }


def run(part, root, old, dest, art, workers):
    dest.mkdir(parents=True, exist_ok=True)
    lock = dest / "design-shift-lock.json"
    models = frozen_models(art)
    if part == "confirm":
        policy = json.loads(lock.read_text())
        if hashes(art) != policy["models"]:
            raise ValueError("Confirmatory fits do not match the frozen calibration")
    cohorts = truth_data(root, old, part, workers)
    pred = {f: samples(models, a, y) for f, (_, a, y) in cohorts.items()}
    if part == "calibration":
        records = [(cohorts[f][0], pred[f]) for f in FAMILIES]
        weights = {k: score_weights(records, v) for k, v in POOLS.items()}
        write_json(lock, {"models": hashes(art), "calibration_records": 512, "weights": weights})
        return
    report, arrays = {}, {}
    for f, (truth, amp, y) in cohorts.items():
        forecast = pred[f]
        for name, weights in policy["weights"].items():
            forecast[name] = mixture(forecast, weights, 94473)
        metrics, errors = {}, {}
        arrays.update(
            {f + "-" + k: v for k, v in (("true", truth), ("currents", amp), ("counts", y))}
        )
        for name, p in forecast.items():
            e = energy(p, truth)
            lo, hi = np.quantile(p, [0.05, 0.95], axis=1)
            hits = ((truth >= lo) & (truth <= hi)).mean(0)
            metrics[name] = {
                "energy": float(e.mean()),
                "coverage90": float(hits.mean()),
                "width90": float((hi - lo).mean()),
                "coverage90_per_param": hits.tolist(),
            }
            errors[name] = e
            arrays[f + "-" + name + "-energy"] = e
        ix = np.random.default_rng(18837).integers(len(truth), size=(10000, len(truth)))
        differences = {}
        for chosen in ("one-step", "diffusion-mixture"):
            for name in errors.keys() - {chosen}:
                delta = errors[chosen] - errors[name]
                differences[chosen + " minus " + name] = {
                    "mean": float(delta.mean()),
                    "ci95": np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
                }
        report[f] = {
            "records": len(truth),
            "draws": DRAWS,
            "methods": metrics,
            "paired": dict(sorted(differences.items())),
        }
    write_json(dest / "design-shift-results.json", report)
    np.savez_compressed(dest / "design-shift-scores.npz", **arrays)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=tuple(SETTINGS))
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.part, args.run, args.design, args.out, args.artifacts, args.workers)
