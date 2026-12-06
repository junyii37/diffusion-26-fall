"""Fit and compare three-count predictors on training donors and held development donors."""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from .cross_current_score import write_json
from .frontier_curves import (
    CurveLibrary,
    add_mechanism,
    design_features,
    mechanistic_features,
    predict_curves,
)
from .frontier_data import ROOT, allen
from .frontier_network import SEEDS, draw, train_net


def make_rows(cells, library, root, hh, with_truth):
    rows = []
    for c in cells:
        y = c.counts[c.cal]
        pred = predict_curves(library, c.amp, c.cal, y, c.donor)
        feat = design_features(c.amp, c.cal, y, pred)
        if hh:
            pred.update(mechanistic_features(root, c.key, c.amp, c.cal, y, pred["donor"]))
        row = {
            "key": c.key,
            "group": c.donor,
            "amp": c.amp,
            "cal": c.cal,
            "held": c.held,
            "anchors": y,
            "features": feat,
            "pred": pred,
            "scale": max(2.0, np.sqrt(y.max() + 1)),
        }
        if with_truth:
            row["truth"] = c.counts[c.held]
        rows.append(row)
    return rows


def train_trees(rows, mech):
    features, targets, weights = [], [], []
    for r in rows:
        h = r["held"]
        features.append(add_mechanism(r["features"], r["pred"], mech, r["anchors"])[h])
        residual = r["truth"] - r["pred"]["linear"][h]
        targets.append(residual / r["scale"])
        weights.extend([r["scale"] / len(h)] * len(h))
    x, y, w = np.concatenate(features), np.concatenate(targets), np.array(weights)
    models = {
        "boost": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=150,
            learning_rate=0.065,
            max_leaf_nodes=10,
            min_samples_leaf=45,
            l2_regularization=2,
            early_stopping=False,
            random_state=7100,
        ),
        "extra-trees": ExtraTreesRegressor(
            n_estimators=160,
            max_features=0.85,
            min_samples_leaf=15,
            max_depth=12,
            n_jobs=1,
            random_state=7100,
        ),
    }
    return {name: model.fit(x, y, sample_weight=w) for name, model in models.items()}


def tree_predictions(models, rows, mech):
    xx = [add_mechanism(r["features"], r["pred"], mech, r["anchors"])[r["held"]] for r in rows]
    cut = np.cumsum([len(x) for x in xx])[:-1]
    all_x = np.concatenate(xx)
    output = {}
    for name, model in models.items():
        pieces = np.split(model.predict(all_x), cut)
        output[name] = [
            (r["pred"]["linear"][r["held"]] + r["scale"] * v).clip(0.0)
            for r, v in zip(rows, pieces)
        ]
    return output


def fit_arm(root, mech, train, dev):
    folder = root / "fits"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"trees-{mech}.pkl"
    trees = train_trees(train, mech)
    p.write_bytes(pickle.dumps(trees, protocol=5))
    scores = tree_predictions(trees, dev, mech)
    seed_predictions = {}
    for kind in ("median", "diffusion"):
        all_runs = []
        for seed in SEEDS:
            state = train_net(train, mech, kind, seed)
            torch.save(state, folder / f"{kind}-{mech}-{seed}.pt")
            all_runs.append(draw(state, dev))
        scores[kind] = [np.median(np.stack(p), axis=0) for p in zip(*all_runs)]
        seed_predictions[kind] = [
            float(np.mean([np.mean(abs(r["truth"] - p)) for r, p in zip(dev, run)]))
            for run in all_runs
        ]
    prefix = "" if mech == "none" else mech + "+"
    return {prefix + k: v for k, v in scores.items()}, seed_predictions


def evaluate_fixed(rows):
    return {
        name: [r["pred"][name][r["held"]] for r in rows]
        for name in rows[0]["pred"]
        if not name.endswith("-spread")
    }


def output_predictions(root, mech, rows, pred, seeds):
    data = []
    for i, r in enumerate(rows):
        data.append(
            {
                "record": r["key"],
                "donor": r["group"],
                "held_pA": r["amp"][r["held"]].tolist(),
                "region": ["upper" if j > r["cal"][-1] else "interior" for j in r["held"]],
                "truth": r["truth"].tolist(),
                "pred": {k: v[i].tolist() for k, v in pred.items()},
            }
        )
    with gzip.GzipFile(filename=str(root / f"development-{mech}.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    write_json(root / f"training-seeds-{mech}.json", seeds)
    values = {
        k: float(np.mean([np.mean(abs(r["truth"] - v)) for r, v in zip(rows, seq)]))
        for k, seq in pred.items()
    }
    print(mech, sorted(values.items(), key=lambda e: e[1]), flush=True)


def fit(root, mech):
    cells, _ = allen(root)
    train_cells = [c for c in cells if c.arm == "train"]
    lib = CurveLibrary(train_cells)
    need_hh = mech != "none"
    train = make_rows(train_cells, lib, root, need_hh, True)
    dev = make_rows([c for c in cells if c.arm == "dev"], lib, root, need_hh, True)
    p = evaluate_fixed(dev)
    learned, seeds = fit_arm(root, mech, train, dev)
    p.update(learned)
    output_predictions(root, mech, dev, p, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--mechanism", choices=["none", "abc", "diff"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.run, args.mechanism)
