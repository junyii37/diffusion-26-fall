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

STUDIES = {"replication": (912027, 512), "precision": (187413, 4096)}
TARGET = "diffusion-mixture"
CONTROLS = ("control-mixture", "adjusted-ABC", "ABC", "MAF", "scratch", "prior", "ConDiSim")


def directory(seed, artifacts=ART):
    return artifacts if seed == SEEDS[0] else artifacts / f"seed-{seed}"


def model_hashes(folder):
    return {
        key: hashlib.sha256((folder / key).read_bytes()).hexdigest()
        for key in ("balanced-diffusion.pt", "balanced-flow.pt", "condisim.pt")
    }


def lock_models(root, old, dest, workers, artifacts=ART):
    first = json.loads((dest / "design-shift-lock.json").read_text())
    cohorts = truth_data(root, old, "calibration", workers)
    lock = {}
    for seed in SEEDS:
        folder = directory(seed, artifacts)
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


def prepare(root, old, dest, workers, study="replication", artifacts=ART):
    lock = json.loads((dest / "replication-lock.json").read_text())
    if any(model_hashes(directory(s, artifacts)) != lock[str(s)]["models"] for s in SEEDS):
        raise ValueError("Model changed since the replication lock")
    groups = simulate_truths(root, old, *STUDIES[study], workers)
    data = {
        f + "-" + k: v
        for f, values in groups.items()
        for k, v in zip(("true", "currents", "counts"), values, strict=True)
    }
    np.savez_compressed(dest / f"{study}-truth.npz", **data)


def score_block(models, ddpm, cfg, truth, amps, counts, salt):
    pred = samples(models, amps, counts, seed_offset=salt)
    for k, weights in cfg["weights"].items():
        pred[k] = mixture(pred, weights, 94473 + salt)
    raw = ddpm.posterior(torch.tensor(context(amps, counts)), seed=78502 + salt)
    pred["ConDiSim-raw"] = raw
    pred["ConDiSim"] = raw.clip(0, 1)
    out = {"ConDiSim/out-of-support": ((raw < 0) | (raw > 1)).mean(axis=(1, 2))}
    for name, p in pred.items():
        out[name + "/energy"] = energy(p, truth)
        lo, hi = np.quantile(p, [0.05, 0.95], axis=1)
        out[name + "/coverage90"] = ((truth >= lo) & (truth <= hi)).mean(1)
        out[name + "/width90"] = (hi - lo).mean(1)
    return out


def evaluate(seed, root, dest, study="replication", artifacts=ART):
    cfg = json.loads((dest / "replication-lock.json").read_text())[str(seed)]
    folder = directory(seed, artifacts)
    if model_hashes(folder) != cfg["models"]:
        raise ValueError("Model changed since the replication lock")
    models = frozen_models(folder)
    ddpm = load_condisim(folder)
    path = dest / f"{study}-truth.npz"
    digest = hashlib.sha256(
        path.read_bytes() + json.dumps(cfg, sort_keys=True).encode()
    ).hexdigest()[:16]
    work = root / study
    cache = work / f"{seed}-{digest}"
    cache.mkdir(parents=True, exist_ok=True)
    output = {}
    with np.load(path) as dataset:
        for i, f in enumerate(FAMILIES):
            group = [dataset[f + "-" + k] for k in ("true", "currents", "counts")]
            if len(group[0]) != STUDIES[study][1]:
                raise ValueError("Unexpected study size")
            for j, start in enumerate(range(0, len(group[0]), 512)):
                target = cache / f"{f}-{j}.npz"
                if not target.exists():
                    salt = 0 if study == "replication" else 92179 + 1931 * (i * 8 + j)
                    block = score_block(
                        models, ddpm, cfg, *(v[start : start + 512] for v in group), salt
                    )
                    tmp = target.with_suffix(".pending.npz")
                    np.savez_compressed(tmp, **block)
                    tmp.replace(target)
                with np.load(target) as block:
                    for name in block.files:
                        output.setdefault(f + "/" + name, []).append(block[name])
                print(f"{study}, seed {seed}, {f}, block {j + 1} complete", flush=True)
    np.savez_compressed(
        work / f"scores-{seed}.npz", **{k: np.concatenate(v) for k, v in output.items()}
    )


def bootstrap_means(differences, repetitions):
    rng = np.random.default_rng(98631)
    n = len(differences)
    result = []
    for start in range(0, repetitions, 100):
        ix = rng.integers(n, size=(min(100, repetitions - start), n))
        result.append(differences[ix].mean(axis=1))
    return np.concatenate(result)


def aggregate(root, dest, study="replication"):
    rows = {}
    for seed in SEEDS:
        with np.load(root / study / f"scores-{seed}.npz") as z:
            for k in z.files:
                rows.setdefault(k, []).append(z[k])
    arrays = {k: np.stack(v) for k, v in rows.items()}
    np.savez_compressed(dest / f"{study}-scores.npz", **arrays)
    report = {}
    for f in FAMILIES:
        methods = sorted({k.split("/")[1] for k in arrays if k.startswith(f + "/")})
        scores = {}
        others = [k for k in methods if k != TARGET]
        differences = np.stack(
            [
                (arrays[f + "/" + TARGET + "/energy"] - arrays[f + "/" + k + "/energy"]).mean(0)
                for k in others
            ],
            axis=1,
        )
        boot = bootstrap_means(differences, 20000 if study == "precision" else 10000)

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
                "ci95": np.quantile(boot[:, others.index(k)], [0.025, 0.975]).tolist(),
            }
            if study == "precision" and k in CONTROLS:
                paired[k]["familywise_upper"] = float(
                    np.quantile(
                        boot[:, others.index(k)], 1 - 0.05 / (len(FAMILIES) * len(CONTROLS))
                    )
                )
        gate = all(
            max(paired[k]["by_seed"]) < 0
            and paired[k].get("familywise_upper", paired[k]["ci95"][1]) < 0
            for k in CONTROLS
        )
        report[f] = {
            "records": STUDIES[study][1],
            "draws": 128,
            "training_seeds": list(SEEDS),
            "methods": scores,
            "ConDiSim_out_of_support_fraction": float(
                arrays[f + "/ConDiSim/out-of-support"].mean()
            ),
            "diffusion_mixture_minus": paired,
            "passes_preregistered_comparison": gate,
        }
    write_json(dest / f"{study}-results.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("lock", "prepare", "evaluate", "report"))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--study", choices=tuple(STUDIES), default="replication")
    cli.add_argument("--artifacts", type=Path, default=ART)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "lock":
        lock_models(args.run, args.design, args.out, args.workers, args.artifacts)
    elif args.command == "prepare":
        prepare(args.run, args.design, args.out, args.workers, args.study, args.artifacts)
    elif args.command == "evaluate":
        evaluate(args.seed, args.run, args.out, args.study, args.artifacts)
    else:
        aggregate(args.run, args.out, args.study)
