"""Ordered-boosting library control on the identical training designs and covariates."""

import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

from .frontier_curves import CurveLibrary, add_mechanism
from .frontier_data import ROOT, allen
from .frontier_fit import make_rows, output_predictions


def predict(model, rows, mech):
    xx = [add_mechanism(r["features"], r["pred"], mech, r["anchors"])[r["held"]] for r in rows]
    cuts = np.cumsum([len(a) for a in xx])[:-1]
    z = np.split(model.predict(np.concatenate(xx)), cuts)
    return [(r["pred"]["linear"][r["held"]] + e * r["scale"]).clip(0) for r, e in zip(rows, z)]


def run(root):
    cells, _ = allen(root)
    train = [c for c in cells if c.arm == "train"]
    lib = CurveLibrary(train)
    rows = make_rows(train, lib, root, True, True)
    dev = make_rows([c for c in cells if c.arm == "dev"], lib, root, True, True)
    target = np.concatenate(
        [(r["truth"] - r["pred"]["linear"][r["held"]]) / r["scale"] for r in rows]
    )
    weights = np.concatenate([np.full(len(r["held"]), r["scale"] / len(r["held"])) for r in rows])
    pred = {}
    for mech in ("none", "abc", "diff"):
        x = np.concatenate(
            [add_mechanism(r["features"], r["pred"], mech, r["anchors"])[r["held"]] for r in rows]
        )
        model = CatBoostRegressor(
            iterations=350,
            depth=5,
            learning_rate=0.045,
            loss_function="MAE",
            random_seed=7100,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x, target, sample_weight=weights)
        model.save_model(str(root / "fits" / f"cat-{mech}.cbm"))
        label = "catboost" if mech == "none" else mech + "+catboost"
        pred[label] = predict(model, dev, mech)
    output_predictions(root, "catboost", dev, pred, {})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    args = cli.parse_args()
    run(args.run)
