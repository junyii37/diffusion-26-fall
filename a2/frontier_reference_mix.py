"""Give the published diffusion control the same independent mixture calibration."""

import argparse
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
    energy,
    frozen_models,
    mixture,
    samples,
    score_weights,
    truth_data,
)
from .frontier_replication import CONTROLS, TARGET, bootstrap_means, directory, model_hashes

POOL = ("ABC", "adjusted-ABC", "MAF", "ConDiSim")


def calibrate(root, old, dest, seed, artifacts, workers):
    folder = directory(seed, artifacts)
    cfg = json.loads((dest / "replication-lock.json").read_text())[str(seed)]
    if model_hashes(folder) != cfg["models"]:
        raise ValueError("Reference mixture models differ from the original model lock")
    models, ddpm = frozen_models(folder), load_condisim(folder)
    records = []
    for truth, amps, counts in truth_data(root, old, "calibration", workers).values():
        pred = samples(models, amps, counts)
        pred["ConDiSim"] = ddpm.posterior(torch.tensor(context(amps, counts))).clip(0, 1)
        records.append((truth, pred))
    weights = score_weights(records, POOL)
    write_json(
        dest / f"reference-mixture-{seed}.json", {"models": cfg["models"], "weights": weights}
    )


def evaluate(root, dest, seed, artifacts):
    folder = directory(seed, artifacts)
    cfg = json.loads((dest / f"reference-mixture-{seed}.json").read_text())
    if model_hashes(folder) != cfg["models"]:
        raise ValueError("Reference mixture models differ from locked calibration")
    models, ddpm = frozen_models(folder), load_condisim(folder)
    scores = {}
    with np.load(dest / "precision-truth.npz") as data:
        for i, family in enumerate(FAMILIES):
            values = [data[family + "-" + k] for k in ("true", "currents", "counts")]
            result = []
            for j, start in enumerate(range(0, len(values[0]), 512)):
                truth, amps, counts = (a[start : start + 512] for a in values)
                salt = 92179 + 1931 * (i * 8 + j)
                pred = samples(models, amps, counts, seed_offset=salt)
                shape = (len(truth), 128, 1)
                marks = {k: np.full(shape, k == "ConDiSim") for k in POOL}
                select = mixture(marks, cfg["weights"], 94473 + salt)[:, :, 0]
                pred["ConDiSim"] = ddpm.selected_posterior(
                    torch.tensor(context(amps, counts)), select, seed=78502 + salt
                ).clip(0, 1)
                generated = mixture(pred, cfg["weights"], 94473 + salt)
                result.append(energy(generated, truth))
            scores[family] = np.concatenate(result)
    work = root / "precision"
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / f"reference-mixture-{seed}.npz", **scores)


def aggregate(root, dest):
    allscores = {}
    report = {}
    with np.load(dest / "precision-scores.npz") as previous:
        for f in FAMILIES:
            target = previous[f + "/" + TARGET + "/energy"]
            rows = []
            for seed in SEEDS:
                with np.load(root / "precision" / f"reference-mixture-{seed}.npz") as d:
                    rows.append(d[f])
            ref = np.stack(rows)
            allscores[f] = ref
            methods = {k: previous[f + "/" + k + "/energy"] for k in CONTROLS}
            methods["ConDiSim-mixture"] = ref
            diffs = {k: target - v for k, v in methods.items()}
            boot = bootstrap_means(np.stack([d.mean(0) for d in diffs.values()], axis=1), 20000)
            contrast = {
                k: {
                    "mean": float(d.mean()),
                    "by_seed": d.mean(1).tolist(),
                    "ci95": np.quantile(boot[:, j], [0.025, 0.975]).tolist(),
                    "upper16": float(np.quantile(boot[:, j], 1 - 0.05 / 16)),
                }
                for j, (k, d) in enumerate(diffs.items())
            }
            all_methods = {
                k.split("/")[1]: previous[k]
                for k in previous.files
                if k.startswith(f + "/") and k.endswith("/energy")
            }
            all_methods["ConDiSim-mixture"] = ref
            candidates = (TARGET, "ConDiSim-mixture")
            count = len(candidates) * (len(all_methods) - 1) * len(FAMILIES)
            exploration = {}
            for candidate in candidates:
                ds = {
                    k: all_methods[candidate] - v for k, v in all_methods.items() if k != candidate
                }
                xb = bootstrap_means(np.stack([v.mean(0) for v in ds.values()], axis=1), 20000)
                bounds = {
                    k: {
                        "mean": float(v.mean()),
                        "by_seed": v.mean(1).tolist(),
                        "adjusted_upper": float(np.quantile(xb[:, j], 1 - 0.05 / count)),
                    }
                    for j, (k, v) in enumerate(ds.items())
                }
                exploration[candidate] = {
                    "contrasts": bounds,
                    "all_lower": all(
                        t["adjusted_upper"] < 0 and max(t["by_seed"]) < 0 for t in bounds.values()
                    ),
                }
            report[f] = {
                "reference_mixture_energy": float(ref.mean()),
                "exploratory_comparisons": count,
                "exploratory_candidates": exploration,
                "target_energy": float(target.mean()),
                "reference_by_seed": ref.mean(1).tolist(),
                "paired_target_minus": contrast,
                "all_eight_pass": all(
                    max(d["by_seed"]) < 0 and d["upper16"] < 0 for d in contrast.values()
                ),
            }
    write_json(dest / "reference-mixture-results.json", report)
    np.savez_compressed(dest / "reference-mixture-scores.npz", **allscores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("calibrate", "evaluate", "report"))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=71)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "calibrate":
        calibrate(args.run, args.design, args.out, args.seed, args.artifacts, args.workers)
    elif args.command == "evaluate":
        evaluate(args.run, args.out, args.seed, args.artifacts)
    else:
        aggregate(args.run, args.out)
