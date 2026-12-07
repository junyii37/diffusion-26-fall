"""Aggregate paired cell-level decisions, uncertainty and prediction errors."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .closed_loop import METHODS, POLICIES
from .closed_loop_fit import DOC, RUN, SEEDS

SETS = ("simulation", "allen-original", "allen-complete", "human-exploratory")


def paired(d, groups=None):
    d = np.asarray(d, dtype=float)
    groups = np.arange(len(d)) if groups is None else np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=d)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(327907)
    values = []
    for _ in range(40):
        ix = rng.integers(len(unique), size=(250, len(unique)))
        values.extend(sums[ix].sum(1) / sizes[ix].sum(1))
    return [float(d.mean()), *np.quantile(values, [0.025, 0.975]).tolist()]


def aggregate(run, doc):
    doc.mkdir(exist_ok=True, parents=True)
    report = {}
    for dataset in SETS:
        fits = []
        for s in SEEDS:
            with np.load(run / f"{dataset}-{s}.npz") as f:
                fits.append(dict(f))
        meta = ("amp", "held", "truth", "group", "key", "unit_truth")
        data = {k: (fits[0][k] if k in meta else np.stack([f[k] for f in fits])) for k in fits[0]}
        np.savez_compressed(doc / f"scores-{dataset}.npz", **data)
        groups = data["group"]
        metrics = {m: data[m].mean(0) for m in ("common_mae", "mechanistic_mae")}
        true_fraction = float(np.mean(data["read"][0, :, 0, 0, 0] == 0))
        detail = {}
        for i, method in enumerate(METHODS):
            for j, policy in enumerate(POLICIES):
                key = f"{method}/{policy}"
                row = {k: v[:, i, j, :].mean(0).tolist() for k, v in metrics.items()}
                row["all_three_silent_fraction"] = float(
                    (data["read"][:, :, i, j, :] == 0).all(axis=-1).mean()
                )
                diff = metrics["common_mae"][:, i, j] - metrics["common_mae"][:, 0, 0, -1, None]
                row["three_minus_fixed_three"] = paired(diff[:, 2], groups)
                row["two_minus_fixed_three"] = paired(diff[:, 1], groups)
                row["two_saves_one"] = bool(row["two_minus_fixed_three"][2] < 0.5)
                row["three_minus_threshold"] = paired(
                    metrics["common_mae"][:, i, j, 2] - metrics["common_mae"][:, 0, 1, 2], groups
                )
                row["three_minus_matched_flow"] = paired(
                    metrics["common_mae"][:, i, j, 2] - metrics["common_mae"][:, 1, j, 2], groups
                )
                row["per_seed_mae"] = data["common_mae"][:, :, i, j, -1].mean(1).tolist()
                if dataset == "simulation":
                    for k in ("energy", "parameter_ae", "cover", "width"):
                        row[k] = data[k][:, :, i, j].mean((0, 1)).tolist()
                    e = data["energy"].mean(0)
                    row["parameter_score_minus_fixed"] = paired(e[:, i, j, 2] - e[:, i, 0, 2])
                detail[key] = row
        report[dataset] = {
            "n": len(groups),
            "independent_groups": len(np.unique(groups)),
            "first_silent_fraction": true_fraction,
            "methods": detail,
        }
    (doc / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, k, label in zip(
        axs,
        SETS[:3],
        ["Simulated cells", "Allen, initial cohort", "Allen, complete cohort"],
        strict=True,
    ):
        for method, policy, title, color in (
            ("one-step", "fixed", "Fixed", "#74787b"),
            ("one-step", "threshold", "Threshold", "#9e6730"),
            ("one-step", "eig", "One-step / information", "#982b33"),
            ("one-step", "risk", "One-step / count error", "#12607b"),
            ("bank", "risk", "Bank / count error", "#33774a"),
        ):
            y = report[k]["methods"][f"{method}/{policy}"]["common_mae"]
            ax.plot([1, 2, 3], y, marker="o", ms=3, color=color, label=title)
        ax.set(
            title=f"{label} (n={report[k]['n']})",
            xticks=[1, 2, 3],
            xlabel="Measurements",
            ylim=(0, None),
        )
        ax.spines[["right", "top"]].set_visible(False)
    axs[0].set_ylabel("Held-current MAE (spikes)")
    axs[0].legend(frameon=False, fontsize=7)
    fig.savefig(doc / "current-selection.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--run", type=Path, default=RUN)
    c.add_argument("--doc", type=Path, default=DOC)
    a = c.parse_args()
    aggregate(a.run, a.doc)
