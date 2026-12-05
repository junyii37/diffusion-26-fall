"""Figures for the paired cross-current benchmark and independent waveform audit."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cross_current_data import cohort
from .cross_current_fit import SEEDS
from .cross_current_score import MECH, forecasts, write_json

BLUE, TEAL, ORANGE, GRAY = "#39647c", "#00796d", "#a54c30", "#717779"


def finish(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def curves_figure(root, dest, cs):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), layout="constrained")
    # Index-based examples chosen without outcomes or method ranks.
    for i, (ax, c) in enumerate(zip(axes, [cs[0], cs[len(cs) // 2], cs[-1]])):
        x, cal = c["x"], c["cal"]
        per = [forecasts(root, c, s) for s in SEEDS]
        w = json.loads((root / "development-lock.json").read_text())["weights"]
        lin = per[0]["linear"]
        raw = np.mean([r[MECH] for r in per], 0)
        blend = lin + np.where(x > x[cal[-1]], w["upper"], w["interior"]) * (raw - lin)
        ax.axvspan(x[cal[-1]], x[-1], color="#efece6")
        ax.plot(x, lin, color=BLUE, ls="--", label="Linear")
        ax.plot(x, blend, color=TEAL, lw=1.6, label="Frozen blend")
        ax.scatter(
            x[c["held"]],
            c["y"][c["held"]],
            s=22,
            facecolor="white",
            edgecolor="#252525",
            label="Held out",
            zorder=4,
        )
        ax.scatter(x[cal], c["y"][cal], c="#252525", marker="s", s=27, label="Given", zorder=5)
        ax.set(title=f"Cell {c['cell']}", xlabel="Injected current (pA)")
        if i == 0:
            ax.set_ylabel("Spike count")
            ax.legend(frameon=False, fontsize=7)
    finish(fig, dest / "curves.png")


def performance(root, dest, cells):
    summary = json.loads((dest / "results.json").read_text())
    ext = json.loads((dest / "external/results.json").read_text())
    methods = [
        "nearest-current",
        "linear",
        "power-law",
        "shape-library",
        "ABC",
        "diffusion",
        "DE-prior-96",
        "DE-ABC-96",
        "DE-diffusion-96",
        MECH,
        "dev-blend",
        "empirical-tree",
        "mechanism-tree",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5), sharey=True, layout="constrained")
    for ax, group, heading in zip(axes, [summary, ext], ["A   Primary test", "B   Second tabulation"]):
        for i, k in enumerate(methods):
            p = group["methods"][k]
            ax.plot([p["interior"], p["upper"]], [i, i], color="#c6c9c7", zorder=1)
            ax.scatter(p["interior"], i, c=TEAL, s=22, label="Interior" if i == 0 else None)
            ax.scatter(
                p["upper"], i, c=ORANGE, marker="^", s=26, label="Upper extrapolation" if i == 0 else None
            )
        ax.set(
            xscale="log",
            xlabel="Cell-averaged absolute error (spikes; log scale)",
            title=f"{heading}, {group['locked_cells']} cells",
            yticks=np.arange(len(methods)),
            yticklabels=methods,
        )
        ax.legend(frameon=False, fontsize=8)
    axes[0].invert_yaxis()
    finish(fig, dest / "benchmark.png")

    # Benchmark calibration objective and withheld prediction along the same search trajectory.
    names = ["prior", "ABC", "diffusion"]
    budgets = [16, 48, 96]
    costs = {}
    for name in names:
        costs[name] = {}
        for b in budgets:
            fit = [
                json.loads((root / "predictions" / "test" / f"{c['cell']}-{s}.json").read_text())[
                    "training_mae"
                ][f"DE-{name}-{b}"]
                for c in cells
                for s in SEEDS
            ]
            costs[name][b] = dict(
                calibration=float(np.mean(fit)), test=summary["methods"][f"DE-{name}-{b}"]["all"]
            )
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.3), layout="constrained")
    for name, col in zip(names, [GRAY, BLUE, TEAL]):
        for ax, key, title in zip(
            axes,
            ["calibration", "test"],
            ["A   Best online fitting error", "B   Error on unseen currents"],
        ):
            ax.plot(budgets, [costs[name][b][key] for b in budgets], "-o", c=col, label=name)
            ax.set(
                xticks=budgets,
                xlabel="Parameter proposals per cell",
                ylabel="Mean absolute error (spikes)",
                title=title,
            )
    axes[1].legend(frameon=False, fontsize=8)
    finish(fig, dest / "budget.png")
    write_json(dest / "budget.json", costs)


def waves(root, dest):
    src = root / "predictions/external"
    stats = json.loads((src / "waveforms.json").read_text())
    write_json(dest / "waveform-audit.json", stats)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.8), layout="constrained", sharex=True)
    for ax, path in zip(axes, sorted(src.glob("raw-*.npz")), strict=True):
        cell = path.stem.split("-")[1]
        with np.load(path) as d:
            t, obs, model = d["t"], d["obs"], d["model"]
        mask = (t >= 200) & (t <= 650)
        # First elite by calibration loss, fixed seed 71. Center each trace on its own prestimulus baseline.
        ax.plot(
            t[mask],
            obs[mask] - np.median(obs[(t > 100) & (t < 250)]),
            c="#202525",
            lw=0.85,
            label="Recorded",
        )
        ax.plot(
            t[mask],
            model[0, mask] - np.median(model[0, (t > 100) & (t < 250)]),
            c=ORANGE,
            lw=0.75,
            label="Fitted HH",
        )
        ax.axvline(270, c="#999", lw=0.8, ls=":")
        ax.set(title=f"Cell {cell}", ylabel="Voltage above rest (mV)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("Time (ms)")
    finish(fig, dest / "waveform-audit.png")


def run(root, dest):
    test = [c for c in cohort(root) if not c["dev"]]
    curves_figure(root, dest, test)
    performance(root, dest, test)
    waves(root, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--output", type=Path, default=Path("docs/cross-current"))
    args = p.parse_args()
    run(args.run, args.output)
