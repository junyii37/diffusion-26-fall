"""Render the project report's figures from archived results.

No training, simulation, timing, or statistical fitting is performed here.
Run from any directory: python scripts/plot_project_results.py
To render only the supplementary figures used in the main report:
    python scripts/plot_project_results.py --figures sampling-budget stimulus-grid

The stimulus and budget figures read only CSV files and require no model checkpoints or
PyTorch. Their provenance JSON files record source hashes, selected columns,
aggregation rules, and the full-precision values displayed by each figure.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "response-transfer"
OUTPUT = ROOT / "docs" / "report-figures"
SUPPLEMENT = ROOT / "docs" / "sampling-supplement"
METHODS = (
    ("point", "Point estimate", "s"),
    ("point-residual", "Point + residuals", "^"),
    ("diffusion", "One-step student", "o"),
    ("mdn", "Mixture density network", "D"),
    ("flow", "Conditional spline flow", "v"),
    ("target-trained", "Target-trained classifier*", "P"),
)
BUDGET_METHODS = (
    ("diffusion", "Distilled + refined", "o", "#b96933", "-"),
    ("scratch", "From scratch", "s", "#6f7782", "--"),
    ("point-residual", "Residual ensemble", "^", "#4d8668", "-"),
    ("mdn", "MDN", "D", "#80709a", "-"),
    ("flow", "Spline flow", "v", "#3e7397", "-"),
)
SAMPLE_COUNTS = (8, 16, 32, 64, 128)


def plot_probability_cost():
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


def configure_style():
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
        "savefig.facecolor": "white",
    })


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_provenance(stem, source_path, details):
    provenance = {
        "source": source_path.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "renderer": Path(__file__).relative_to(ROOT).as_posix(),
        "operation": "Render archived CSV values; no new simulation, timing, training, or statistical fitting.",
        **details,
    }
    (OUTPUT / f"{stem}.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n"
    )


def save_figure(fig, stem):
    for ext in ("png", "pdf"):
        options = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=240, **options)
    plt.close(fig)
    print(f"Created {OUTPUT.relative_to(ROOT)}/{stem}.png, .pdf, and .provenance.json")


def plot_sampling_budget():
    source_path = SUPPLEMENT / "budgets.csv"
    source_rows = read_csv(source_path)
    rows = []
    for key, label, _, _, _ in BUDGET_METHODS:
        selected = sorted(
            (row for row in source_rows if row["method"] == key),
            key=lambda row: int(row["samples"]),
        )
        if tuple(int(row["samples"]) for row in selected) != SAMPLE_COUNTS:
            raise ValueError(f"Expected one archived row per sample budget for {key}")
        rows.extend({
            "method": key,
            "label": label,
            "samples": int(row["samples"]),
            "brier_5": float(row["brier_5"]),
            "total_ms": float(row["total_ms"]),
        } for row in selected)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.32, top=0.88, wspace=0.15)
    handles = []
    for key, label, marker, color, linestyle in BUDGET_METHODS:
        selected = [row for row in rows if row["method"] == key]
        values = [row["brier_5"] for row in selected]
        for ax, column in zip(axes, ("samples", "total_ms")):
            line, = ax.plot(
                [row[column] for row in selected], values,
                label=label, color=color, marker=marker, linestyle=linestyle,
                linewidth=1.6, markersize=5.3, markerfacecolor="white",
                markeredgewidth=1.35, zorder=3,
            )
            if ax is axes[0]:
                handles.append(line)

    axes[0].set_xscale("log", base=2)
    axes[0].set_xlim(6.8, 150)
    axes[0].xaxis.set_major_locator(FixedLocator(SAMPLE_COUNTS))
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes[0].set_xlabel("Parameter samples, K (log₂ scale)", labelpad=8)
    axes[0].set_ylabel("5 ms Brier score (lower is better)", labelpad=9)
    axes[0].set_title("(a) Parameter sample budget", loc="left", pad=12)
    axes[1].set_xlim(0, 18)
    axes[1].xaxis.set_major_locator(FixedLocator((0, 4, 8, 12, 16)))
    axes[1].set_xlabel("Three-stimulus prediction time (ms)", labelpad=8)
    axes[1].set_title("(b) Complete prediction cost", loc="left", pad=12)
    for ax in axes:
        ax.set_ylim(0.064, 0.0774)
        ax.yaxis.set_major_locator(FixedLocator((0.064, 0.068, 0.072, 0.076)))
        ax.minorticks_off()
        ax.grid(axis="y", color="#e8ebee", linewidth=0.75)
        ax.set_axisbelow(True)

    fig.legend(handles, [entry[1] for entry in BUDGET_METHODS],
               loc="lower center", bbox_to_anchor=(0.53, 0.083), ncol=3,
               frameon=False, columnspacing=2.2, handletextpad=0.7, fontsize=9)
    fig.text(0.075, 0.045,
             "4,096 simulated cells; target: 5 ms, 810 pA. Each curve connects K = 8, 16, 32, 64, 128.",
             color="#60666e", fontsize=8.3)
    fig.text(0.075, 0.012,
             "CPU median time: cached-feature encoding + K parameter samples + K simulations for each of three stimuli.",
             color="#60666e", fontsize=8.3)

    write_provenance("sampling-budget", source_path, {
        "panels": {
            "a": {"x_column": "samples", "x_scale": "log base 2", "y_column": "brier_5"},
            "b": {"x_column": "total_ms", "x_scale": "linear", "y_column": "brier_5"},
        },
        "selection": "Five distribution methods; K = 8, 16, 32, 64, 128. The point-estimate row is not part of a sample-budget curve.",
        "brier_definition": "Archived pooled mean Brier at 5 ms, 810 pA, over two cohorts of 2,048 cells; averages the scores of disjoint K-sample blocks from each 128-sample archive.",
        "timing_definition": "Archived single-thread CPU p50 total_ms: cached-feature encoding, generation of K parameter samples, and replay of all K samples at each of the three stimuli. Voltage acquisition and waveform-feature precomputation are excluded.",
        "uncertainty": "The curves show archived point estimates. Confidence intervals are available in the source CSV but are not drawn.",
        "styles": [{"method": key, "label": label, "marker": marker, "color": color,
                    "linestyle": style} for key, label, marker, color, style in BUDGET_METHODS],
        "values": rows,
    })
    save_figure(fig, "sampling-budget")


def plot_stimulus_grid():
    source_path = SUPPLEMENT / "grid.csv"
    source_rows = read_csv(source_path)
    rows = [{
        "method": row["method"],
        "duration_ms": float(row["duration_ms"]),
        "current_pA": float(row["current_pA"]),
        "rate": float(row["rate"]),
        "brier": float(row["brier"]),
        "delta_vs_point": float(row["delta_vs_point"]),
    } for row in source_rows if row["method"] == "diffusion"]
    durations = sorted({row["duration_ms"] for row in rows})
    currents = sorted({row["current_pA"] for row in rows})
    if len(rows) != 40 or len(durations) != 5 or len(currents) != 8:
        raise ValueError("Expected a complete 5-duration by 8-current stimulus grid")
    by_cell = {(row["duration_ms"], row["current_pA"]): row for row in rows}
    if len(by_cell) != len(rows):
        raise ValueError("Duplicate stimulus-grid entries")
    rates = np.asarray([[by_cell[(duration, current)]["rate"]
                         for current in currents] for duration in durations])
    differences = np.asarray([[by_cell[(duration, current)]["delta_vs_point"]
                               for current in currents] for duration in durations])
    transition = (rates >= 0.2) & (rates <= 0.8)
    region_masks = {"low_incidence": rates < 0.2, "transition": transition, "high_incidence": rates > 0.8}
    region_summary = {key: {"stimulus_combinations": int(mask.sum()),
                            "mean_delta_vs_point": float(differences[mask].mean())}
                      for key, mask in region_masks.items()}

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.subplots_adjust(left=0.065, right=0.948, bottom=0.29, top=0.88, wspace=0.25)
    incidence_cmap = LinearSegmentedColormap.from_list("incidence", ("#f4f6f8", "#3e7397"))
    images = [
        axes[0].imshow(rates, origin="lower", cmap=incidence_cmap, norm=Normalize(0, 1), aspect="auto"),
        axes[1].imshow(differences, origin="lower", cmap="RdBu_r",
                       norm=TwoSlopeNorm(vmin=-0.045, vcenter=0, vmax=0.045), aspect="auto"),
    ]
    for ax, values, is_rate in zip(axes, (rates, differences), (True, False)):
        ax.set_xticks(range(len(currents)), [f"{value:g}" for value in currents], fontsize=8.5)
        ax.set_yticks(range(len(durations)), [f"{value:g}" for value in durations])
        ax.set_xlabel("Current (pA; discrete levels)", labelpad=8)
        ax.set_ylabel("Duration (ms; discrete levels)", labelpad=8)
        ax.tick_params(axis="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y in range(len(durations)):
            for x in range(len(currents)):
                value = values[y, x]
                label = f"{value:.0%}" if is_rate else ("0.000" if abs(value) < 0.0005 else f"{value:+.3f}")
                text_color = "white" if (value > 0.60 if is_rate else value < -0.028) else "#202830"
                ax.text(x, y, label, ha="center", va="center", fontsize=8.2, color=text_color)
                if transition[y, x]:
                    ax.add_patch(Rectangle((x - 0.475, y - 0.475), 0.95, 0.95,
                                           fill=False, edgecolor="#1f2933", linewidth=1.25))
        ax.set_xticks(np.arange(-0.5, len(currents), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(durations), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)

    axes[0].set_title("(a) Firing incidence", loc="left", pad=12)
    axes[1].set_title("(b) Student − point-estimate Brier", loc="left", pad=12)
    colorbar_rate = fig.colorbar(images[0], ax=axes[0], fraction=0.043, pad=0.025)
    colorbar_rate.set_ticks((0, 0.5, 1), labels=("0%", "50%", "100%"))
    colorbar_rate.ax.tick_params(labelsize=8.5, length=3)
    colorbar_rate.outline.set_visible(False)
    colorbar_delta = fig.colorbar(images[1], ax=axes[1], fraction=0.043, pad=0.025)
    colorbar_delta.set_ticks((-0.04, -0.02, 0, 0.02, 0.04))
    colorbar_delta.ax.tick_params(labelsize=8.5, length=3)
    colorbar_delta.outline.set_visible(False)
    fig.legend([Line2D([], [], color="#1f2933", marker="s", markersize=8,
                       markerfacecolor="none", markeredgewidth=1.25, linestyle="none")],
               [f"Outlined cells: 20–80% firing incidence ({int(transition.sum())} of 40 combinations)"],
               loc="lower center", bbox_to_anchor=(0.51, 0.13), frameon=False,
               fontsize=9, handletextpad=0.5)
    fig.text(0.065, 0.093,
             "1,024 simulated cells; K = 64. Negative differences indicate lower student error. Axis positions are categorical.",
             color="#60666e", fontsize=8.3)
    fig.text(0.065, 0.045,
             "Mean Brier difference: transition {transition:+.4f}; low incidence {low_incidence:+.4f}; high incidence {high_incidence:+.4f}.".format(
                 **{key: value["mean_delta_vs_point"] for key, value in region_summary.items()}),
             color="#3d4148", fontsize=9)

    write_provenance("stimulus-grid", source_path, {
        "selection": "All 40 rows with method=diffusion; no stimulus combinations omitted.",
        "panels": {
            "a": {"value_column": "rate", "color_limits": [0, 1], "display_rounding": "Nearest whole percent"},
            "b": {"value_column": "delta_vs_point", "color_limits": [-0.045, 0.045], "display_rounding": "Three decimal places; values below 0.0005 in magnitude display as 0.000"},
        },
        "grid_axes": {"x": currents, "x_unit": "pA", "y": durations, "y_unit": "ms",
                      "spacing": "Equal categorical spacing; numeric differences are not to scale."},
        "rate_definition": "Empirical firing incidence from archived simulator truth, pooled over 512 cells from each of two cohorts.",
        "difference_definition": "Archived Brier of the distilled-and-refined student minus Brier of the point-estimate regressor, using K=64 samples for the student.",
        "outline_rule": "0.2 <= rate <= 0.8, applied to empirical simulator-truth incidence in each stimulus combination.",
        "region_aggregation": "Unweighted arithmetic mean of delta_vs_point across the stimulus combinations in each incidence region, computed directly from grid.csv.",
        "regions": region_summary,
        "uncertainty": "Per-combination confidence intervals remain in the source CSV; the heatmap and outlined cells do not encode significance.",
        "values": rows,
    })
    save_figure(fig, "stimulus-grid")


def plot_stimulus_grid_methods():
    source_path = SUPPLEMENT / "grid.csv"
    source_rows = read_csv(source_path)
    method_order = [(key, label) for key, label, _, _, _ in BUDGET_METHODS] + [("point", "Point estimate")]
    durations = sorted({float(row["duration_ms"]) for row in source_rows})
    currents = sorted({float(row["current_pA"]) for row in source_rows})
    if len(durations) != 5 or len(currents) != 8:
        raise ValueError("Expected five durations and eight current amplitudes")
    expected_pairs = {(duration, current) for duration in durations for current in currents}
    matrices, rows = {}, []
    for key, label in method_order:
        selected = [{
            "method": key,
            "label": label,
            "duration_ms": float(row["duration_ms"]),
            "current_pA": float(row["current_pA"]),
            "brier": float(row["brier"]),
        } for row in source_rows if row["method"] == key]
        by_pair = {(row["duration_ms"], row["current_pA"]): row for row in selected}
        if len(selected) != 40 or len(by_pair) != 40 or set(by_pair) != expected_pairs:
            raise ValueError(f"Expected exactly one row for each of 40 stimulus combinations: {key}")
        matrix = np.asarray([[by_pair[(duration, current)]["brier"]
                              for current in currents] for duration in durations])
        if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 0.12)):
            raise ValueError(f"Nonfinite or out-of-range Brier score for the fixed color scale: {key}")
        matrices[key] = matrix
        rows.extend(selected)

    fig, axes = plt.subplots(2, 3, figsize=(8.7, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.35, top=0.92, wspace=0.13, hspace=0.33)
    cmap = LinearSegmentedColormap.from_list("method_brier", ("#f4f6f8", "#3e7397", "#153b57"))
    norm = Normalize(0, 0.12)
    image = None
    for index, (ax, (key, label)) in enumerate(zip(axes.flat, method_order)):
        image = ax.imshow(matrices[key], origin="lower", cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(f"({chr(ord('a') + index)}) {label}", loc="left", fontsize=11, pad=8)
        ax.set_xticks(range(len(currents)), [f"{value:g}" for value in currents],
                      fontsize=9, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(durations)), [f"{value:g}" for value in durations], fontsize=10)
        ax.tick_params(axis="both", length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(currents), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(durations), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.65)
        ax.tick_params(which="minor", bottom=False, left=False)

    fig.text(0.53, 0.225, "Current (pA; discrete levels)", ha="center", fontsize=10.5)
    fig.text(0.015, 0.62, "Duration (ms; discrete levels)", va="center", rotation=90, fontsize=10.5)
    colorbar_ax = fig.add_axes((0.285, 0.16, 0.45, 0.022))
    colorbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal")
    colorbar.set_ticks((0, 0.04, 0.08, 0.12))
    colorbar.set_label("Brier score (lower is better)", fontsize=10, labelpad=5)
    colorbar.ax.tick_params(labelsize=9, length=3)
    colorbar.outline.set_visible(False)
    fig.text(0.078, 0.042,
             "1,024 simulated cells; five distribution methods: K = 64; point estimate: K = 1.",
             color="#60666e", fontsize=9)
    fig.text(0.078, 0.01,
             "All panels share the same color scale. Axis positions are categorical, not proportional to numeric spacing.",
             color="#60666e", fontsize=8.5)

    write_provenance("stimulus-grid-methods", source_path, {
        "selection": "All six methods and all 40 stimulus combinations per method (240 archived rows); no combinations omitted.",
        "value_column": "brier",
        "value_definition": "Archived mean Brier score for each method and stimulus, pooled over 512 simulated cells from each of two cohorts.",
        "panel_order": [{"panel": chr(ord('a') + index), "method": key, "label": label,
                         "parameter_samples": 1 if key == "point" else 64}
                        for index, (key, label) in enumerate(method_order)],
        "grid_axes": {"x": currents, "x_unit": "pA", "y": durations, "y_unit": "ms",
                      "spacing": "Equal categorical spacing; numeric differences are not to scale."},
        "color_scale": {"shared_across_all_panels": True, "limits": [0, 0.12],
                        "interpretation": "Darker colors denote larger Brier scores; lower scores are better."},
        "aggregation": "No new aggregation: each heatmap cell directly uses its archived CSV brier value.",
        "values": rows,
    })
    save_figure(fig, "stimulus-grid-methods")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+",
                        choices=("probability-cost", "sampling-budget", "stimulus-grid", "stimulus-grid-methods"),
                        default=("probability-cost", "sampling-budget", "stimulus-grid", "stimulus-grid-methods"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    renderers = {"probability-cost": plot_probability_cost,
                 "sampling-budget": plot_sampling_budget,
                 "stimulus-grid": plot_stimulus_grid,
                 "stimulus-grid-methods": plot_stimulus_grid_methods}
    for name in args.figures:
        renderers[name]()


if __name__ == "__main__":
    main()
