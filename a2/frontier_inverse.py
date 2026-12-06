"""Use a learned response distribution to select replayable HH parameters from a fixed bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .cross_current_score import write_json
from .cross_current_sim import GRID, curve
from .frontier_curves import CurveLibrary, local_coordinate, registration_features
from .frontier_data import ROOT, allen
from .frontier_fit import make_rows, output_predictions
from .frontier_flow import FLOW_CACHE
from .frontier_network import SEEDS, draw
from .frontier_proposals import CACHE, FROZEN
from .frontier_refine import predict_joint


@lru_cache(maxsize=1)
def bank():
    with np.load(FROZEN / "bank.npz") as z:
        return z["curves"], z["params"]


def interpolation(x):
    curves, _ = bank()
    pos = x * (len(GRID) - 1)
    k = np.minimum(pos.astype(int), len(GRID) - 2)
    return curves[:, k] + (pos - k) * (curves[:, k + 1] - curves[:, k])


def empirical_draws(lib, row, seed):
    amp, y, cal, h = row["amp"], row["anchors"], row["cal"], row["held"]
    k = registration_features(amp, amp[cal], y)
    dist = (((lib.keys - k) / lib.key_scale) ** 2).sum(1)
    dist[lib.donors == row["group"]] = np.inf
    idx = np.argsort(dist, kind="stable")[:25]
    u = local_coordinate(amp[h], amp[cal])
    pool = np.stack([np.interp(u, lib.u[j], lib.residuals[j]) for j in idx])
    rng = np.random.default_rng([int(row["key"]), seed, 72451])
    return max(np.ptp(y), 4) * (
        pool[rng.choice(len(pool), 4, replace=False)] - np.median(pool, axis=0)
    )


def inverse_one(job):
    root, key, x, cal, held, y, center, empirical, neural, donor_guide = job
    _, theta = bank()
    library = interpolation(x)
    anchor = np.abs(library[:, cal] - y).mean(1)
    results, selected = {}, {}
    for name, base in (("abc", CACHE), ("diff", CACHE), ("flow", FLOW_CACHE)):
        with np.load(root / base / f"{key}.npz") as z:
            prefix = "" if name == "flow" else name + "_"
            screen, replay = z[prefix + "screen"], z[prefix + "replay"]
            loss = np.abs(screen[:, cal] - y).mean(1)
            for label, guide in (
                ("anchor", None),
                ("guided", donor_guide),
                ("point-guide", center),
            ):
                total = loss if guide is None else loss + np.abs(screen[:, held] - guide).mean(1)
                results[name + "-" + label] = np.median(
                    replay[np.argsort(total, kind="stable")[:4], :], axis=0
                )[held]
    vals = library[:, held]
    # Only fixed-library indexing uses the cheap grid interpolation. All four
    # chosen vectors are subsequently replayed at the exact commanded currents.
    for name, dist in (
        ("bank-anchor", None),
        ("bank-point-guide", None),
        ("bank-empirical-draws", empirical),
        ("bank-diffusion-draws", neural),
    ):
        outputs, ids = [], []
        for i, seed in enumerate(SEEDS):
            if dist is None:
                d = anchor if name == "bank-anchor" else anchor + np.abs(vals - center).mean(1)
                chosen = np.argsort(d, kind="stable")[:4]
            else:
                chosen = [
                    np.argmin(anchor + np.abs(vals - g.clip(0)).mean(1)) for g in center + dist[i]
                ]
            rng = np.random.default_rng([int(key), seed, 98031])
            sims = [curve(theta[j], x[held], rng.integers(2**32, size=len(held))) for j in chosen]
            outputs.append(np.median(sims, 0))
            ids.append(list(map(int, chosen)))
        results[name] = np.median(outputs, axis=0)
        selected[name] = ids
    return results, selected


def evaluate_inverse(root, rows, lib, workers):
    centers = []
    noise_draws = []
    for seed in SEEDS:
        point = torch.load(
            root / "fits" / f"aug-point-{seed}.pt", weights_only=True, map_location="cpu"
        )
        centers.append(predict_joint(point, rows)["point"])
        state = torch.load(
            root / "fits" / f"diffusion-none-{seed}.pt", weights_only=True, map_location="cpu"
        )
        samples = draw(state, rows, samples=48, return_samples=True)
        noise_draws.append([s[[0, 24, 1, 25]] - np.median(s, axis=0) for s in samples])
    jobs = []
    for i, r in enumerate(rows):
        jobs.append(
            (
                root,
                r["key"],
                r["amp"] / r["amp"][-1],
                r["cal"],
                r["held"],
                r["anchors"],
                np.median([c[i] for c in centers], axis=0),
                [empirical_draws(lib, r, seed) for seed in SEEDS],
                [v[i] for v in noise_draws],
                r["pred"]["donor"][r["held"]],
            )
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = list(pool.map(inverse_one, jobs))
    pred = {k: [p[k] for p, _ in outputs] for k in outputs[0][0]}
    selected = {r["key"]: sel for r, (_, sel) in zip(rows, outputs)}
    return pred, selected


def run(root, workers):
    cells, _ = allen(root)
    lib = CurveLibrary([c for c in cells if c.arm == "train"])
    dev = make_rows([c for c in cells if c.arm == "dev"], lib, root, False, True)
    pred, ids = evaluate_inverse(root, dev, lib, workers)
    write_json(root / "development-bank-indices.json", ids)
    output_predictions(root, "inverse", dev, pred, {})
    errors = []
    for r in dev:
        vals = interpolation(r["amp"] / r["amp"][-1])[:, r["held"]]
        errors.append(float(abs(vals - r["truth"]).mean(1).min()))
    write_json(
        root / "development-oracle.json",
        {
            "optimistic_mean_spikes": float(np.mean(errors)),
            "description": "Lowest held MAE among 6144 frozen interpolated curves using the development answers. No predictive use.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.run, args.workers)
