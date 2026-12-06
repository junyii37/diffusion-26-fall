"""Create blind forecasts and score a separately committed prediction file."""

import argparse
import gzip
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostRegressor

from .cross_current_score import write_json
from .frontier_boost import predict as cat_predict
from .frontier_compare import add_ensembles, blend, metrics, paired
from .frontier_curves import CurveLibrary
from .frontier_data import DOCS, ROOT, allen
from .frontier_external import external
from .frontier_fit import evaluate_fixed, make_rows, tree_predictions
from .frontier_flow import run as run_flow
from .frontier_inverse import evaluate_inverse
from .frontier_network import SEEDS, draw
from .frontier_proposals import run as run_hh
from .frontier_refine import predict_joint

BLIND = "blind-forecasts.json.gz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def ensemble(predictions):
    return [np.median(np.stack(v), axis=0) for v in zip(*predictions)]


def predict_all(root, rows, library, workers):
    fitted = root / "fits"
    predictions = evaluate_fixed(rows)
    for mech in ("none", "abc", "diff"):
        prefix = "" if mech == "none" else mech + "+"
        trees = pickle.loads((fitted / f"trees-{mech}.pkl").read_bytes())
        predictions.update({prefix + k: v for k, v in tree_predictions(trees, rows, mech).items()})
        cat = CatBoostRegressor()
        cat.load_model(str(fitted / f"cat-{mech}.cbm"))
        predictions[prefix + "catboost"] = cat_predict(cat, rows, mech)
        for kind in ("median", "diffusion"):
            predictions[prefix + kind] = ensemble(
                [draw(read_state(fitted / f"{kind}-{mech}-{s}.pt"), rows) for s in SEEDS]
            )
    aug = pickle.loads((fitted / "aug-trees.pkl").read_bytes())
    predictions.update({"aug-" + k: v for k, v in tree_predictions(aug, rows, "none").items()})
    for kind in ("point", "quantile", "joint"):
        ps = [predict_joint(read_state(fitted / f"aug-{kind}-{s}.pt"), rows) for s in SEEDS]
        for k in ps[0]:
            predictions["aug-" + k] = ensemble([p[k] for p in ps])
    for name in ("four-step-implicit", "four-step-diffusion"):
        predictions[name] = ensemble(
            [draw(read_state(fitted / f"{name}-{s}.pt"), rows, steps=4) for s in SEEDS]
        )
    inverse, ids = evaluate_inverse(root, rows, library, workers)
    for k, seq in inverse.items():
        if k in predictions:
            for a, b in zip(seq, predictions[k]):
                np.testing.assert_array_equal(a, b)
        predictions[k] = seq
    return predictions, ids


def forecast(root, dest, workers):
    lock = json.loads((dest / "lock.json").read_text())
    if not lock["passes_development"]:
        raise ValueError("No contender passed the locked development criterion")
    for name, h in lock["checkpoint_sha256"].items():
        if digest(root / "fits" / name) != h:
            raise ValueError(f"Unexpected checkpoint: {name}")
    training, _ = allen(root, arms=("train",))
    cells, _ = allen(root, arms=("complete", "partial-test"), anchor_only=True)
    cells += external(root, anchor_only=True)
    if any(np.isfinite(c.counts[c.held]).any() for c in cells):
        raise ValueError("Blind inputs contain held responses")
    library = CurveLibrary(training)
    run_hh(root, cells, workers)
    run_flow(root, cells, workers)
    rows = make_rows(cells, library, root, True, False)
    pred, ids = predict_all(root, rows, library, workers)
    public = []
    for i, (r, c) in enumerate(zip(rows, cells)):
        public.append(
            {
                "record": r["key"],
                "donor": c.donor,
                "cohort": c.arm,
                "amp": c.amp.tolist(),
                "anchors": r["anchors"].tolist(),
                "cal": r["cal"].tolist(),
                "held_pA": c.amp[c.held].tolist(),
                "region": ["upper" if j > c.cal[-1] else "interior" for j in c.held],
                "pred": {k: v[i].tolist() for k, v in pred.items()},
            }
        )
    add_ensembles(public)
    expected = set(json.loads((dest / "development.json").read_text())["methods"])
    for r in public:
        for k, w in lock["stacks"].items():
            r["pred"][k] = blend(r["pred"], r["region"], w)
        if set(r["pred"]) != expected:
            raise ValueError(f"Blind methods differ from development: {expected ^ set(r['pred'])}")
        if not np.isfinite(list(r["pred"].values())).all():
            raise ValueError("Invalid predictions")
    for name, data in [(BLIND, public), ("blind-bank-indices.json.gz", ids)]:
        with gzip.GzipFile(filename=str(dest / name), mode="wb", mtime=0) as f:
            f.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    write_json(
        dest / "prediction-receipt.json",
        {
            "predictions": digest(dest / BLIND),
            "bank_indices": digest(dest / "blind-bank-indices.json.gz"),
            "lock": digest(dest / "lock.json"),
            "records": len(public),
            "methods": len(expected),
        },
    )


def score(root, dest):
    receipt = json.loads((dest / "prediction-receipt.json").read_text())
    if (
        digest(dest / BLIND) != receipt["predictions"]
        or digest(dest / "lock.json") != receipt["lock"]
    ):
        raise ValueError("Receipt, model lock and blind predictions must agree")
    lock = json.loads((dest / "lock.json").read_text())
    with gzip.open(dest / BLIND, "rt") as f:
        public = json.load(f)
    cells, _ = allen(root, arms=("complete", "partial-test"))
    cells += external(root, anchor_only=False)
    actual = {c.key: c for c in cells}
    truth = []
    for r in public:
        c = actual.pop(r["record"])
        np.testing.assert_array_equal(c.amp[c.held], r["held_pA"])
        np.testing.assert_array_equal(c.counts[c.cal], r["anchors"])
        assert c.donor == r["donor"] and c.arm == r["cohort"]
        r["truth"] = c.counts[c.held].tolist()
        truth.append({"record": c.key, "held_pA": r["held_pA"], "count": r["truth"]})
    if actual:
        raise ValueError("Missing blind forecasts")
    report = {}
    for arm in ("complete", "partial-test", "external"):
        rows = [r for r in public if r["cohort"] == arm]
        m = metrics(rows)
        rank = sorted(m, key=lambda k: m[k]["mae"])
        candidate, ctrl = lock["candidate"], lock["control"]
        pairs = [
            (candidate, ctrl),
            ("abc+diffusion", "abc+median"),
            ("bank-diffusion-draws", "bank-point-guide"),
            ("bank-diffusion-draws", "bank-empirical-draws"),
            (candidate, "linear"),
            (candidate, rank[0]),
        ]
        report[arm] = {
            "cells": len(rows),
            "donors_or_dates": len({r["donor"] for r in rows}),
            "held": sum(len(r["truth"]) for r in rows),
            "silent_anchor_cells": sum(min(r["anchors"]) == 0 for r in rows),
            "ranking": rank,
            "methods": m,
            "paired": {a + " minus " + b: paired(rows, a, b) for a, b in pairs},
        }
    write_json(dest / "blind-results.json", report)
    with gzip.GzipFile(filename=str(dest / "blind-outcomes.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(truth, separators=(",", ":"), allow_nan=False).encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["predict", "score"])
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, default=DOCS)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "predict":
        forecast(args.run, args.out, args.workers)
    else:
        score(args.run, args.out)
