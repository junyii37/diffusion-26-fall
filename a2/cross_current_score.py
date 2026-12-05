"""Lock development-only choices and score paired, cell-level forecasts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .cross_current_data import cohort
from .cross_current_fit import SEEDS
from .cross_current_predict import calibrate_curve

MECH = "DE-diffusion-96+residual"
EMP = "shape-library+residual"


def forecasts(root, c, seed):
    split = c.get("source", "dev" if c["dev"] else "test")
    p = root / "predictions" / split / f"{c['cell']}-{seed}.json"
    b = json.loads(p.read_text())
    y = c["y"][c["cal"]]
    if b["observed"] != y.tolist() or b["x"] != c["x"].tolist():
        raise ValueError("Calibration mismatch")
    pred = {k: np.array(v) for k, v in b["predictions"].items()}
    pred[EMP] = calibrate_curve(pred["shape-library"], c["x"], c["cal"], y)
    return pred


def masks(c):
    h = c["held"]
    return {"all": h, "interior": h[h < c["cal"][-1]], "upper": h[h > c["cal"][-1]]}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def lock(root):
    cells = [c for c in cohort(root) if c["dev"]]
    grid = np.linspace(0, 1, 21)
    losses = {s: [] for s in ("interior", "upper")}
    errors = {k: [] for k in ("linear", MECH)}
    for c in cells:
        per_seed = {s: [] for s in losses}
        maxima = {k: [] for k in errors}
        for seed in SEEDS:
            p = forecasts(root, c, seed)
            for mode, idx in masks(c).items():
                if mode == "all":
                    for k in errors:
                        maxima[k].append(np.abs(p[k][idx] - c["y"][idx]).max())
                    continue
                mix = p["linear"][idx, None] + grid * (p[MECH][idx, None] - p["linear"][idx, None])
                per_seed[mode].append(np.abs(mix - c["y"][idx, None]).mean(0))
        for s in losses:
            losses[s].append(np.mean(per_seed[s], axis=0))
        for k in errors:
            # One algorithm seed is fixed for this interval experiment.
            errors[k].append(float(maxima[k][0]))
    weights = {s: float(grid[np.argmin(np.mean(v, axis=0))]) for s, v in losses.items()}
    rank = min(len(cells), int(np.ceil(0.9 * (len(cells) + 1))))
    widths = {k: float(np.sort(v)[rank - 1]) for k, v in errors.items()}
    result = dict(
        dev_ids=[c["cell"] for c in cells],
        weights=weights,
        grid=grid.tolist(),
        loss={s: np.mean(v, axis=0).tolist() for s, v in losses.items()},
        band_halfwidth=widths,
        band_rank=rank,
        band_seed=SEEDS[0],
    )
    write_json(root / "development-lock.json", result)


def regression_features(c, p, use_mechanism):
    x, cal = c["x"], c["cal"]
    a = x[cal]
    y = c["y"][cal]
    scale = max(5.0, float(np.ptp(y)), float(np.max(y)) * 0.3)
    basis = np.column_stack(
        (
            x / x[-1],
            x / 100.0,
            (x - a[1]) / (a[-1] - a[1]),
            np.min(abs(x[:, None] - a), axis=1) / x[-1],
            p["linear"] / scale,
            np.tile(np.r_[a / x[-1], y / 50.0, scale / 50.0], (len(x), 1)),
        )
    )
    if use_mechanism:
        basis = np.column_stack((basis, (p[MECH] - p["linear"]) / scale))
    return basis, scale


def train_trees(root, dev):
    nets = {}
    for seed in SEEDS:
        for use in (False, True):
            feats, targets, weights = [], [], []
            for c in dev:
                pred = forecasts(root, c, seed)
                f, s = regression_features(c, pred, use)
                h = c["held"]
                feats.append(f[h])
                targets.append((c["y"][h] - pred["linear"][h]) / s)
                weights.extend([1 / len(h)] * len(h))
            model = ExtraTreesRegressor(
                n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=517, n_jobs=1
            )
            model.fit(np.vstack(feats), np.concatenate(targets), sample_weight=weights)
            nets[seed, use] = model
    return nets


def add_models(c, p, seed, settings, trees):
    parts = masks(c)
    mixed = p["linear"].copy()
    for s, w in settings["weights"].items():
        ix = parts[s]
        mixed[ix] += w * (p[MECH][ix] - mixed[ix])
    p["dev-blend"] = mixed
    for use, name in ((False, "empirical-tree"), (True, "mechanism-tree")):
        f, scale = regression_features(c, p, use)
        y = np.maximum(0, p["linear"] + trees[seed, use].predict(f) * scale)
        y[c["cal"]] = c["y"][c["cal"]]
        p[name] = y


def paired(delta, indices):
    delta = np.asarray(delta)
    boot = delta[indices].mean(1)
    return dict(
        delta=float(delta.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        wins=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta > 0).sum()),
    )


def score(root, dest, test_override=None):
    settings = json.loads((root / "development-lock.json").read_text())
    cells = cohort(root)
    dev = [c for c in cells if c["dev"]]
    test = [c for c in cells if not c["dev"]] if test_override is None else test_override
    if settings["dev_ids"] != [c["cell"] for c in dev]:
        raise ValueError("Development lock mismatch")
    trees = train_trees(root, dev)
    rows = []
    bands = {k: [] for k in settings["band_halfwidth"]}
    indiv = []
    for c in test:
        per_seed = []
        for seed in SEEDS:
            p = forecasts(root, c, seed)
            add_models(c, p, seed, settings, trees)
            metrics = {}
            for method, curve in p.items():
                diff = curve - c["y"]
                metrics[method] = {s: float(np.abs(diff[ix]).mean()) for s, ix in masks(c).items()}
                metrics[method]["bias"] = float(diff[c["held"]].mean())
                if seed == SEEDS[0] and method in bands:
                    bands[method].append(
                        np.max(abs(diff[c["held"]])) <= settings["band_halfwidth"][method]
                    )
            per_seed.append(metrics)
            for j in c["held"]:
                rows.append(
                    {
                        "cell": c["cell"],
                        "seed": seed,
                        "current_pA": c["x"][j],
                        "region": "upper" if j > c["cal"][-1] else "interior",
                        "observed": c["y"][j],
                        **{m: round(v[j], 6) for m, v in p.items()},
                    }
                )
        indiv.append(
            dict(
                cell=c["cell"],
                cal_current=c["x"][c["cal"]].tolist(),
                cal_count=c["y"][c["cal"]].tolist(),
                by_seed=per_seed,
            )
        )
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "held-predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    averaged = {
        m: {
            s: np.array([[v[m][s] for v in c["by_seed"]] for c in indiv])
            for s in ("all", "interior", "upper", "bias")
        }
        for m in indiv[0]["by_seed"][0]
    }
    summary = {m: {s: float(a.mean()) for s, a in vals.items()} for m, vals in averaged.items()}
    for m, vals in averaged.items():
        summary[m]["by_seed"] = vals["all"].mean(0).tolist()
    idx = np.random.default_rng(6641).integers(len(test), size=(10000, len(test)))
    contrasts = [
        ("dev-blend", "linear"),
        (MECH, "linear"),
        ("DE-diffusion-96", "DE-prior-96"),
        ("DE-diffusion-16", "DE-prior-16"),
        (MECH, "DE-ABC-96+residual"),
        ("mechanism-tree", "empirical-tree"),
        ("dev-blend", EMP),
        ("dev-blend", "empirical-tree"),
    ]
    comparisons = {
        m + " minus " + r: {
            s: paired((averaged[m][s] - averaged[r][s]).mean(1), idx)
            for s in ("all", "interior", "upper")
        }
        for m, r in contrasts
    }
    results = dict(
        development=settings,
        seeds=SEEDS,
        locked_cells=len(test),
        calibration_cells=len(dev),
        distinct_held=sum(len(c["held"]) for c in test),
        counts_by_region={m: sum(len(masks(c)[m]) for c in test) for m in ("interior", "upper")},
        methods=summary,
        paired=comparisons,
        bands_covered={k: int(np.sum(v)) for k, v in bands.items()},
        lock_sha256=hashlib.sha256((root / "development-lock.json").read_bytes()).hexdigest(),
    )
    write_json(dest / "results.json", results)
    write_json(dest / "per-cell.json", indiv)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["lock", "score"])
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--output", type=Path, default=Path("docs/cross-current"))
    args = p.parse_args()
    if args.stage == "lock":
        lock(args.run)
    else:
        score(args.run, args.output)
