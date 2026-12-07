"""Render the project report's probability/cost figure from archived results.

No training, simulation, timing, or statistical fitting is performed here.
Run from any directory: python scripts/plot_project_results.py
"""

from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "response-transfer"
OUTPUT = ROOT / "docs" / "report-figures"
METHODS = (
    ("point", "Point estimate", "s"),
    ("point-residual", "Point + residuals", "^"),
    ("diffusion", "One-step student", "o"),
    ("mdn", "Mixture density network", "D"),
    ("flow", "Conditional spline flow", "v"),
    ("target-trained", "Target-trained classifier*", "P"),
)


def main():
    cohorts = [json.loads((SOURCE / f"{s}.json").read_text()) for s in ("test", "repeat")]
    timing = json.loads((SOURCE / "timing.json").read_text())
    weights = np.asarray([d["n"] for d in cohorts], dtype=float)
    weights /= weights.sum()
    rows = []
    for key, label, marker in METHODS:
        brier = float(np.dot(weights, [d["methods"][key]["brier"][1] for d in cohorts]))
        rows.append({
            "method": key,
            "label": label,
            "marker": marker,
            "brier_5ms": brier,
            "encoding_readout_ms": timing[key]["readout_ms_p50_p95"][0],
            "readout_three_queries_ms": timing[key]["all_three_queries_ms_p50_p95"][0],
        })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "probability-cost.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "marker"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k != "marker"} for row in rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8b9098",
        "axes.linewidth": 0.7,
        "xtick.color": "#3d4148",
        "ytick.color": "#3d4148",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.35, top=0.89, wspace=0.16)
    gray, accent = "#697681", "#c56b2a"
    handles, labels = [], []
    for ax, column, title, ticks, limits in zip(
        axes,
        ("encoding_readout_ms", "readout_three_queries_ms"),
        ("(a) Encoding and parameter readout", "(b) Readout and all three stimulus queries"),
        ([0.25, 0.5, 1, 2, 4], [0.25, 0.5, 1, 2, 4, 8, 16]),
        ((0.22, 4.6), (0.22, 17.5)),
    ):
        ax.set_xscale("log")
        ax.set_xlim(*limits)
        ax.set_ylim(0.052, 0.102)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.minorticks_off()
        ax.grid(axis="y", color="#e8ebee", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xlabel("Median single-cell latency (ms, log scale)", labelpad=8)
        for row in rows:
            is_student = row["method"] == "diffusion"
            is_target = row["method"] == "target-trained"
            color = accent if is_student else gray
            dot = ax.scatter(
                row[column], row["brier_5ms"],
                marker=row["marker"], s=78 if is_student else 54,
                facecolor="white" if is_target else color,
                edgecolor=color, linewidth=1.25,
                zorder=5 if is_student else 3,
            )
            if ax is axes[0]:
                handles.append(dot)
                labels.append(row["label"])
        # Label the closely spaced distribution methods without joining them.
        offsets = (
            {"diffusion": (8, 13), "flow": (-5, 13)},
            {"diffusion": (-9, 16), "flow": (-6, -20)},
        )[int(ax is axes[1])]
        for row in rows:
            if row["method"] in offsets:
                dx, dy = offsets[row["method"]]
                ax.annotate(
                    f"{row[column]:.2f} ms", (row[column], row["brier_5ms"]),
                    xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", fontsize=9,
                    color=accent if row["method"] == "diffusion" else gray,
                )
    axes[0].set_ylabel("5 ms Brier score (lower is better)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.055),
               ncol=3, frameon=False, columnspacing=1.8, handletextpad=0.5, fontsize=9)
    fig.text(0.08, 0.025, "* Uses additional labels for the target stimuli. Timings start from cached voltage features.",
             color="#60666e", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"probability-cost.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Created {OUTPUT.relative_to(ROOT)}/probability-cost.png, .pdf, and .csv")


if __name__ == "__main__":
    main()
