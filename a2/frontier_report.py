"""Render the prospective comparison and its paired uncertainty."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .frontier_data import DOCS


def plot(dest=DOCS):
    lock = json.loads((dest / "lock.json").read_text())
    report = json.loads((dest / "blind-results.json").read_text())
    c, b = lock["candidate"], lock["control"]
    arms = ("complete", "partial-test", "external")
    labels = ("Allen · complete", "Allen · partial labels", "iSteps")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.8, 3.1), layout="constrained", width_ratios=(1.25, 1)
    )
    ys = np.arange(len(arms))[::-1]
    series = [
        ("linear", "Linear", "#858585", "o"),
        ("bank-diffusion-draws", "Replayed HH", "#80592d", "^"),
        (b, "Matched point control", "#30343c", "s"),
        (c, "Response diffusion ensemble", "#00768c", "o"),
    ]
    for i, (key, label, color, marker) in enumerate(series):
        vals = [report[a]["methods"][key]["mae"] for a in arms]
        left.scatter(
            vals, ys + (i - 1.5) * 0.105, marker=marker, s=33, c=color, label=label, zorder=3
        )
    left.set(
        yticks=ys,
        yticklabels=labels,
        ylim=(-0.7, 2.7),
        xlabel="Mean absolute error (spikes)",
        title="Held-current prediction",
    )
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.24), ncol=2, frameon=False, fontsize=8)
    left.set_xlim(left=0)
    right.axvline(0, color="#777777", lw=0.8)
    for j, a in enumerate(arms):
        d = report[a]["paired"][c + " minus " + b]
        lo, hi = d["ci95"]
        right.hlines(ys[j], lo, hi, lw=1.8, color="#00768c")
        right.scatter(d["mean"], ys[j], s=32, color="#00768c", zorder=3)
    right.set(
        yticks=ys,
        yticklabels=labels,
        ylim=(-0.7, 2.7),
        xlabel="Diffusion minus point control (spikes)",
        title="Paired difference, 95% interval",
    )
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    fig.savefig(dest / "blind-comparison.png", dpi=190)
    plt.close(fig)


def plot_parameters(dest=DOCS):
    report = json.loads((dest / "replication-results.json").read_text())
    labels = [
        ("diffusion-mixture", "Adjusted ABC + diffusion"),
        ("control-mixture", "Matched control mixture"),
        ("one-step", "One-step diffusion"),
        ("adjusted-ABC", "Regression-adjusted ABC"),
        ("MAF", "Conditional flow"),
        ("scratch", "One-step, trained from scratch"),
        ("ConDiSim", "ConDiSim adaptation"),
        ("old-one-step", "Earlier one-step diffusion"),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(9.2, 3.4), sharex=True, sharey=True, layout="constrained"
    )
    y = np.arange(len(labels))[::-1]
    for ax, (arm, title) in zip(
        axes,
        (("original", "Original current designs"), ("new-training-designs", "New current designs")),
        strict=True,
    ):
        for i, (key, _) in enumerate(labels):
            score = report[arm]["methods"][key]
            color = "#006d77" if key == "diffusion-mixture" else "#737d80"
            vals = score["energy_by_seed"]
            ax.hlines(y[i], min(vals), max(vals), lw=1.7, color=color)
            ax.scatter(
                vals, np.repeat(y[i], 3), facecolors="white", edgecolors=color, s=16, zorder=2
            )
            ax.scatter(score["energy"], y[i], color=color, marker="D", s=23, zorder=3)
        ax.set(
            yticks=y,
            yticklabels=[label for _, label in labels],
            title=title,
            xlabel="Parameter energy score (lower is better)",
        )
        ax.grid(axis="x", alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest / "parameter-comparison.png", dpi=190)
    plt.close(fig)


def plot_precision(dest=DOCS):
    report = json.loads((dest / "reference-mixture-results.json").read_text())
    timing = json.loads((dest / "posterior-latency.json").read_text())["timings"]
    repeat = json.loads((dest / "reference-mixture-latency.json").read_text())["timings"]
    timing.update(repeat)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.6, 3.7), layout="constrained", width_ratios=(1.3, 1)
    )
    comps = ("control-mixture", "ConDiSim-mixture", "ConDiSim", "adjusted-ABC")
    ys = np.array([3, 2, 1, 0])
    left.axvline(0, color="#222831", lw=0.8)
    for f, name, off, color, marker in (
        ("original", "Original designs", 0.12, "#006d77", "o"),
        ("new-training-designs", "New designs", -0.12, "#985937", "s"),
    ):
        pairs = report[f]["paired_target_minus"]
        center = [1000 * pairs[k]["mean"] for k in comps]
        bound = [1000 * pairs[k]["upper16"] for k in comps]
        left.hlines(ys + off, center, bound, color=color, lw=1.2)
        left.scatter(bound, ys + off, marker="|", s=60, c=color)
        left.scatter(center, ys + off, marker=marker, s=28, c=color, label=name, zorder=3)
    left.set(
        yticks=ys,
        yticklabels=[
            "Non-diffusion mixture",
            "ConDiSim mixture",
            "ConDiSim adaptation",
            "Adjusted ABC",
        ],
        ylim=(-0.6, 3.5),
        xlabel="Energy difference × 1,000 (left favors mixture)",
        title="Diffusion mixture minus comparator",
    )
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.23), ncol=2, frameon=False, fontsize=8)
    series = [
        ("one-step", "One-step diffusion"),
        ("adjusted-ABC", "Adjusted ABC"),
        ("diffusion-mixture", "Diffusion mixture"),
        ("MAF", "Conditional flow"),
        ("ConDiSim-mixture", "ConDiSim mixture"),
        ("ConDiSim", "ConDiSim adaptation"),
    ]
    for i, (k, label) in enumerate(series):
        j = len(series) - 1 - i
        val = timing[k]
        col = "#006d77" if k == "diffusion-mixture" else "#5b6368"
        right.hlines(j, val["q25"], val["q75"], color=col, lw=2)
        right.scatter(val["median"], j, s=26, c=col)
    right.set(
        yticks=np.arange(len(series))[::-1],
        yticklabels=[label for _, label in series],
        xscale="log",
        xlabel="Milliseconds per recording (log scale)",
        title="Time to draw 128 parameter vectors",
    )
    for ax in (left, right):
        ax.grid(axis="x", alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest / "precision-comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    plot_parameters()
    plot_precision()
