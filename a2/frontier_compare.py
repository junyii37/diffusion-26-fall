"""Development-only comparison, donor-cross-fitted stacking, and model lock."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from .cross_current_score import write_json
from .frontier_data import DOCS, ROOT

SECTIONS = ("none", "abc", "diff", "aug", "sampler", "inverse", "catboost")
# Both stacks use the same fitting procedure, constraints, donor folds and regions.
CONTROL_POOL = (
    "linear",
    "Hill",
    "donor",
    "registered",
    "population-GP",
    "aug-boost",
    "aug-extra-trees",
    "aug-point",
    "aug-quantile",
    "abc+median",
    "abc+boost",
    "catboost",
    "abc+catboost",
    "four-step-implicit",
    "bank-point-guide",
)
DIFF_POOL = (
    "abc+diffusion",
    "diff+median",
    "diffusion",
    "four-step-diffusion",
    "aug-joint-combined",
    "bank-diffusion-draws",
)


def requires_diffusion(name):
    return (
        name.startswith("diff")
        or "diffusion" in name
        or name.startswith("aug-joint")
        or name == "stack-with-diffusion"
    )


def collected(root):
    by_id = {}
    for section in SECTIONS:
        with gzip.open(root / f"development-{section}.json.gz", "rt") as handle:
            data = json.load(handle)
        for row in data:
            k = row["record"]
            if k not in by_id:
                by_id[k] = row
            else:
                old = by_id[k]
                for field in ("truth", "donor", "held_pA", "region"):
                    if old[field] != row[field]:
                        raise ValueError(f"Inconsistent development targets for {k}")
                for name, value in row["pred"].items():
                    if name in old["pred"]:
                        np.testing.assert_array_equal(old["pred"][name], value)
                    old["pred"][name] = value
    return list(by_id.values())


def fit_weights(rows, pool):
    all_weights = {}
    for region in ("interior", "upper"):
        design = []
        truth = []
        weight = []
        for r in rows:
            m = np.asarray(r["region"]) == region
            design.extend(np.stack([r["pred"][n] for n in pool], axis=1)[m])
            truth.extend(np.array(r["truth"])[m])
            weight.extend(np.full(m.sum(), 1 / len(m)))
        a = csr_matrix(design)
        b = np.array(truth)
        n = len(b)
        k = len(pool)
        constraints = vstack([hstack([a, -eye(n)]), hstack([-a, -eye(n)])]).tocsr()
        val = linprog(
            np.r_[np.zeros(k), weight],
            A_ub=constraints,
            b_ub=np.r_[b, -b],
            A_eq=np.r_[np.ones(k), np.zeros(n)][None, :],
            b_eq=[1],
            bounds=(0, None),
            method="highs",
        )
        if not val.success:
            raise ValueError(val.message)
        all_weights[region] = {name: float(w) for name, w in zip(pool, val.x[:k]) if w > 1e-8}
    return all_weights


def blend(pred, regions, weights):
    out = []
    for i, region in enumerate(regions):
        out.append(float(sum(weight * pred[k][i] for k, weight in weights[region].items())))
    return out


def add_ensembles(rows):
    # Fixed-size ensemble control: change only the fourth member.
    common = ("median", "aug-point", "aug-boost")
    rules = {
        "ensemble-point": (*common, "abc+median"),
        "ensemble-quantile": (*common, "aug-quantile"),
        "ensemble-implicit": (*common, "four-step-implicit"),
        "ensemble-response-diffusion": (*common, "abc+diffusion"),
    }
    for r in rows:
        for k, members in rules.items():
            r["pred"][k] = np.mean([r["pred"][j] for j in members], axis=0).tolist()


def metrics(rows):
    m = {}
    for name in rows[0]["pred"]:
        errors = [np.abs(np.array(r["pred"][name]) - r["truth"]) for r in rows]
        m[name] = {"mae": float(np.mean([e.mean() for e in errors]))}
        for region in ("upper", "interior"):
            m[name][region] = float(
                np.mean([e[np.array(r["region"]) == region].mean() for r, e in zip(rows, errors)])
            )
    return m


def paired(rows, a, b):
    groups = sorted({r["donor"] for r in rows})
    ds = {g: [] for g in groups}
    for r in rows:
        diff = np.abs(np.array(r["pred"][a]) - r["truth"]) - np.abs(
            np.array(r["pred"][b]) - r["truth"]
        )
        ds[r["donor"]].append(diff.mean())
    sums = np.array([sum(v) for v in ds.values()])
    sizes = np.array([len(v) for v in ds.values()])
    val = np.concatenate(list(ds.values()))
    rng = np.random.default_rng(67329)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    reps = weights @ sums / (weights @ sizes)
    return {
        "mean": float(val.mean()),
        "ci95": np.quantile(reps, [0.025, 0.975]).tolist(),
        "wins": int(sum(val < -1e-8)),
        "ties": int(sum(abs(val) <= 1e-8)),
        "losses": int(sum(val > 1e-8)),
    }


def lock(root=ROOT, dest=DOCS):
    dest.mkdir(parents=True, exist_ok=True)
    rows = collected(root)
    add_ensembles(rows)
    stacks = {}
    fold = [
        int(hashlib.sha256(("weights/" + r["donor"]).encode()).hexdigest()[:8], 16) % 5
        for r in rows
    ]
    for key, pool in (
        ("stack-control", CONTROL_POOL),
        ("stack-with-diffusion", CONTROL_POOL + DIFF_POOL),
    ):
        for j in range(5):
            weights = fit_weights([r for r, h in zip(rows, fold) if h != j], pool)
            for r, h in zip(rows, fold):
                if h == j:
                    r["pred"][key] = blend(r["pred"], r["region"], weights)
        # Coefficients applied prospectively use all development (never blind) responses.
        stacks[key] = fit_weights(rows, pool)
    results = metrics(rows)
    rankings = sorted(results, key=lambda k: results[k]["mae"])
    control = next(k for k in rankings if not requires_diffusion(k))
    candidate = next(k for k in rankings if requires_diffusion(k))
    comparisons = {
        a + " minus " + b: paired(rows, a, b)
        for a, b in [
            (candidate, control),
            ("abc+diffusion", "abc+median"),
            ("bank-diffusion-draws", "bank-point-guide"),
            ("four-step-diffusion", "four-step-implicit"),
            ("stack-with-diffusion", "stack-control"),
        ]
    }
    passed = results[candidate]["mae"] < results[control]["mae"]
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "fits").glob("*"))
    }
    write_json(
        dest / "development.json",
        {
            "cells": len(rows),
            "subjects": len(set(r["donor"] for r in rows)),
            "held": sum(len(r["truth"]) for r in rows),
            "ranking": rankings,
            "methods": results,
            "paired": comparisons,
        },
    )
    write_json(
        dest / "lock.json",
        {
            "candidate": candidate,
            "control": control,
            "passes_development": passed,
            "stacks": stacks,
            "checkpoint_sha256": manifest,
            "oracle": json.loads((root / "development-oracle.json").read_text()),
        },
    )
    with gzip.GzipFile(
        filename=str(dest / "development-forecasts.json.gz"), mode="wb", mtime=0
    ) as f:
        f.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
    print(
        "candidate",
        candidate,
        results[candidate]["mae"],
        "control",
        control,
        results[control]["mae"],
        "pass",
        passed,
    )
    print(comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, default=DOCS)
    args = cli.parse_args()
    lock(args.run, args.out)
