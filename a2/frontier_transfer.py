"""Retrospective biological replay of the frozen seed-71 parameter posteriors."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .cross_current_fit import context
from .cross_current_score import write_json
from .frontier_condisim import load as load_condisim
from .cross_current_sim import curve
from .frontier_compare import metrics, paired
from .frontier_data import DOCS
from .frontier_design_fit import ART
from .frontier_design_shift import frozen_models, mixture, samples

ARMS = ("complete", "external")
COMPONENTS = ("old-one-step", "one-step", "MAF", "scratch", "ABC", "adjusted-ABC")
COUNT = 32


def simulate(job):
    row, param = job
    x = np.array(row["held_pA"]) / max(row["amp"])
    rng = np.random.default_rng([int(row["record"]), 30713])
    seeds = rng.integers(2**32, size=(COUNT, len(x)))
    draws = {}
    for key in COMPONENTS:
        draws[key] = np.stack(
            [curve(p, x, s) for p, s in zip(param[key][:COUNT], seeds, strict=True)]
        )
    # Reuse the same simulator draws for shared parameter vectors in the mixtures.
    for key in ("diffusion-mixture", "control-mixture"):
        member = param[key][:COUNT].astype(int)
        draws[key] = np.stack([draws[COMPONENTS[m]][i] for i, m in enumerate(member)])
    return {
        **{k: row[k] for k in ("record", "donor", "cohort", "held_pA", "region")},
        "draws": {k: y.astype(int).tolist() for k, y in draws.items()},
    }


def predict(dest, workers):
    with gzip.open(dest / "blind-forecasts.json.gz", "rt") as file:
        rows = [r for r in json.load(file) if r["cohort"] in ARMS]
    cfg = json.loads((dest / "design-shift-lock.json").read_text())
    amps = np.stack([np.asarray(r["amp"])[r["cal"]] / max(r["amp"]) for r in rows])
    anchors = np.stack([r["anchors"] for r in rows])
    predicted = samples(frozen_models(ART), amps, anchors)
    marks = {k: np.full((len(rows), 128, 1), i) for i, k in enumerate(COMPONENTS)}
    for k, weights in cfg["weights"].items():
        predicted[k] = mixture(marks, weights, 94473)[:, :, 0]
    jobs = [(r, {k: v[i] for k, v in predicted.items()}) for i, r in enumerate(rows)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(simulate, jobs))
    with gzip.GzipFile(
        filename=str(dest / "posterior-transfer-draws.json.gz"), mode="wb", mtime=0
    ) as f:
        f.write(json.dumps(out, separators=(",", ":")).encode())


def simulate_reference(job):
    record, grid, proposals = job
    gen = np.random.default_rng([int(record), 30713])
    seeds = gen.integers(2**32, size=(COUNT, len(grid)))
    return np.stack([curve(p, grid, s) for p, s in zip(proposals[:COUNT], seeds, strict=True)])


def predict_reference(dest, workers):
    with gzip.open(dest / "blind-forecasts.json.gz", "rt") as f:
        inputs = {r["record"]: r for r in json.load(f) if r["cohort"] in ARMS}
    with gzip.open(dest / "posterior-transfer-draws.json.gz", "rt") as f:
        earlier = json.load(f)
    rows = [inputs[r["record"]] for r in earlier]
    amps = np.stack([np.asarray(r["amp"])[r["cal"]] / max(r["amp"]) for r in rows])
    counts = np.stack([r["anchors"] for r in rows])
    params = load_condisim(ART).posterior(torch.tensor(context(amps, counts))).clip(0, 1)
    weights = json.loads((dest / "reference-mixture-71.json").read_text())["weights"]
    keys = list(weights)
    labels = {k: np.full((len(rows), 128, 1), i) for i, k in enumerate(keys)}
    selected = mixture(labels, weights, 94473)[:, :COUNT, 0]
    jobs = [
        (r["record"], np.asarray(r["held_pA"]) / max(r["amp"]), ps)
        for r, ps in zip(rows, params, strict=True)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ddpm = list(pool.map(simulate_reference, jobs))
    output = []
    for i, r in enumerate(earlier):
        parts = {**r["draws"], "ConDiSim": ddpm[i].astype(int).tolist()}
        combined = [parts[keys[c]][j] for j, c in enumerate(selected[i])]
        output.append(
            {
                "record": r["record"],
                "held_pA": r["held_pA"],
                "draws": {"ConDiSim": parts["ConDiSim"], "ConDiSim-mixture": combined},
            }
        )
    with gzip.GzipFile(
        filename=str(dest / "reference-transfer-draws.json.gz"), mode="wb", mtime=0
    ) as fp:
        fp.write(json.dumps(output, separators=(",", ":")).encode())


def report(dest, reference=False):
    with gzip.open(dest / "posterior-transfer-draws.json.gz", "rt") as f:
        rows = json.load(f)
    if reference:
        with gzip.open(dest / "reference-transfer-draws.json.gz", "rt") as f:
            extra = {r["record"]: r for r in json.load(f)}
        for r in rows:
            e = extra[r["record"]]
            if r["held_pA"] != e["held_pA"]:
                raise ValueError("Reference predictions use different held currents")
            r["draws"].update(e["draws"])
    with gzip.open(dest / "blind-outcomes.json.gz", "rt") as f:
        outcomes = {r["record"]: r for r in json.load(f)}
    answer = {}
    for arm in ARMS:
        group = [r for r in rows if r["cohort"] == arm]
        coverage = {}
        for r in group:
            observed = outcomes[r["record"]]
            if r["held_pA"] != observed["held_pA"]:
                raise ValueError("Current grid changed")
            r["truth"] = np.asarray(observed["count"])
            r["pred"] = {}
            for k, values in r["draws"].items():
                draws = np.array(values)
                r["pred"][k] = np.median(draws, axis=0)
                lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
                coverage.setdefault(k, []).append(((lo <= r["truth"]) & (r["truth"] <= hi)).mean())
        answer[arm] = {
            "records": len(group),
            "held": sum(len(r["held_pA"]) for r in group),
            "draws": COUNT,
            "methods": metrics(group),
            "coverage90": {k: float(np.mean(v)) for k, v in coverage.items()},
            "diffusion_mixture_minus": {
                k: paired(group, "diffusion-mixture", k)
                for k in ("control-mixture", "one-step", "adjusted-ABC", "old-one-step")
            },
        }
        if reference:
            answer[arm]["reference_mixture_minus"] = {
                k: paired(group, "ConDiSim-mixture", k)
                for k in ("diffusion-mixture", "control-mixture", "ConDiSim", "ABC")
            }
    write_json(
        dest
        / ("reference-transfer-results.json" if reference else "posterior-transfer-results.json"),
        answer,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command", choices=("predict", "score", "predict-reference", "score-reference")
    )
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "predict":
        predict(args.out, args.workers)
    elif args.command == "predict-reference":
        predict_reference(args.out, args.workers)
    else:
        report(args.out, args.command == "score-reference")
