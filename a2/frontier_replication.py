"""Replicate the balanced posterior experiment across three fits and ConDiSim."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .cross_current_fit import SEEDS, context
from .cross_current_score import write_json
from .frontier_condisim import load as load_condisim
from .frontier_data import DOCS, ROOT
from .frontier_design_fit import ART, FAMILIES
from .frontier_design_shift import (
    POOLS,
    energy,
    frozen_models,
    mixture,
    samples,
    score_weights,
    simulate_truths,
    truth_data,
)

TARGET = "diffusion-mixture"
CONTROLS = ("control-mixture", "adjusted-ABC", "ABC", "MAF", "scratch", "prior", "ConDiSim")


def directory(seed):
    return ART if seed == SEEDS[0] else ART / f"seed-{seed}"


def model_hashes(folder):
    return {
        key: hashlib.sha256((folder / key).read_bytes()).hexdigest()
        for key in ("balanced-diffusion.pt", "balanced-flow.pt", "condisim.pt")
    }


def lock_models(root, old, dest, workers):
    first = json.loads((dest / "design-shift-lock.json").read_text())
    cohorts = truth_data(root, old, "calibration", workers)
    lock = {}
    for seed in SEEDS:
        folder = directory(seed)
        receipts = model_hashes(folder)
        if seed == SEEDS[0]:
            for name, checksum in first["models"].items():
                if receipts[name] != checksum:
                    raise ValueError("Seed 71 differs from the earlier frozen model")
            ws = first["weights"]
        else:
            models = frozen_models(folder)
            records = [(theta, samples(models, amp, y)) for theta, amp, y in cohorts.values()]
            ws = {k: score_weights(records, names) for k, names in POOLS.items()}
        lock[str(seed)] = {"models": receipts, "weights": ws}
    write_json(dest / "replication-lock.json", lock)


def prepare(root, old, dest, workers):
    lock = json.loads((dest / "replication-lock.json").read_text())
    if any(model_hashes(directory(s)) != lock[str(s)]["models"] for s in SEEDS):
        raise ValueError("Model changed since the replication lock")
    groups = simulate_truths(root, old, 912027, 512, workers)
    data = {
        f + "-" + k: v
        for f, values in groups.items()
        for k, v in zip(("true", "currents", "counts"), values, strict=True)
    }
    np.savez_compressed(dest / "replication-truth.npz", **data)


def evaluate(seed, root, dest):
    cfg = json.loads((dest / "replication-lock.json").read_text())[str(seed)]
    folder = directory(seed)
    if model_hashes(folder) != cfg["models"]:
        raise ValueError("Model changed since the replication lock")
    models = frozen_models(folder)
    ddpm = load_condisim(folder)
    output = {}
    with np.load(dest / "replication-truth.npz") as dataset:
        for f in FAMILIES:
            truth, amps, y = (dataset[f + "-" + k] for k in ("true", "currents", "counts"))
            pred = samples(models, amps, y)
            for k, weights in cfg["weights"].items():
                pred[k] = mixture(pred, weights, 94473)
            raw = ddpm.posterior(torch.tensor(context(amps, y)))
            pred["ConDiSim-raw"] = raw
            pred["ConDiSim"] = raw.clip(0, 1)
            output[f + "/ConDiSim/out-of-support"] = ((raw < 0) | (raw > 1)).mean(axis=(1, 2))
            for name, p in pred.items():
                key = f + "/" + name + "/"
                output[key + "energy"] = energy(p, truth)
                lo, hi = np.quantile(p, [0.05, 0.95], axis=1)
                output[key + "coverage90"] = ((truth >= lo) & (truth <= hi)).mean(1)
                output[key + "width90"] = (hi - lo).mean(1)
    work = root / "replication"
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / f"scores-{seed}.npz", **output)


def aggregate(root, dest):
    rows = {}
    for seed in SEEDS:
        with np.load(root / "replication" / f"scores-{seed}.npz") as z:
            for k in z.files:
                rows.setdefault(k, []).append(z[k])
    arrays = {k: np.stack(v) for k, v in rows.items()}
    np.savez_compressed(dest / "replication-scores.npz", **arrays)
    report = {}
    for f in FAMILIES:
        methods = sorted({k.split("/")[1] for k in arrays if k.startswith(f + "/")})
        scores = {}
        ix = np.random.default_rng(98631).integers(512, size=(10000, 512))
        paired = {}
        for k in methods:
            prefix = f + "/" + k + "/"
            mat = arrays[prefix + "energy"]
            scores[k] = {
                "energy": float(mat.mean()),
                "energy_by_seed": mat.mean(1).tolist(),
                "coverage90": float(arrays[prefix + "coverage90"].mean()),
                "width90": float(arrays[prefix + "width90"].mean()),
            }
            if k == TARGET:
                continue
            diff = arrays[f + "/" + TARGET + "/energy"] - mat
            paired[k] = {
                "mean": float(diff.mean()),
                "by_seed": diff.mean(1).tolist(),
                "ci95": np.quantile(diff.mean(0)[ix].mean(1), [0.025, 0.975]).tolist(),
            }
        gate = all(max(paired[k]["by_seed"]) < 0 and paired[k]["ci95"][1] < 0 for k in CONTROLS)
        report[f] = {
            "records": 512,
            "draws": 128,
            "training_seeds": list(SEEDS),
            "methods": scores,
            "ConDiSim_out_of_support_fraction": float(
                arrays[f + "/ConDiSim/out-of-support"].mean()
            ),
            "diffusion_mixture_minus": paired,
            "passes_preregistered_comparison": gate,
        }
    write_json(dest / "replication-results.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("lock", "prepare", "evaluate", "report"))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "lock":
        lock_models(args.run, args.design, args.out, args.workers)
    elif args.command == "prepare":
        prepare(args.run, args.design, args.out, args.workers)
    elif args.command == "evaluate":
        evaluate(args.seed, args.run, args.out)
    else:
        aggregate(args.run, args.out)
