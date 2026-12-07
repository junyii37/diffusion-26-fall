"""Fixed-waveform tradeoffs and the paired effect of cell-specific assignment."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .waveform_data import DOC, NAMES


def figure(doc):
    def read(name):
        return json.loads((doc / f"{name}.json").read_text())

    primary = [read(s) for s in ("test", "repeat")]
    joint = [read(s) for s in ("joint-test", "joint-repeat")]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for ax, model, title in zip(
        axes[:2],
        ("diffusion", "mechanism"),
        ("Conductance energy score", "Synchrony log loss"),
        strict=True,
    ):
        scores = np.stack([np.array(s[model]["fixed_action_scores"])[:, 0] for s in primary])
        for k, (color, marker) in enumerate([("#176B72", "o"), ("#9B582B", "x")]):
            ax.scatter(
                scores[k], range(len(NAMES)), c=color, marker=marker, s=28, label=f"Cohort {k + 1}"
            )
        ax.set_yticks(range(len(NAMES)), NAMES if ax == axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel("Lower is better")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="x", alpha=0.18)
    axes[0].set_ylabel("Second current, first/last half")
    ax = axes[2]
    for k, (s, color) in enumerate(zip(joint, ("#176B72", "#9B582B"), strict=True)):
        for j, key in enumerate(("adaptive-fixed", "adaptive-shuffled")):
            mean, lo, hi = s["paired"][key]
            ax.errorbar(
                mean,
                1 - j + (0.07 if k == 0 else -0.07),
                xerr=[[mean - lo], [hi - mean]],
                fmt="o" if k == 0 else "x",
                color=color,
                capsize=3,
                ms=5,
            )
    ax.axvline(0, color="#778184", ls=":", lw=1)
    ax.set_yticks([1, 0], ["Fixed", "Shuffled"])
    ax.set_ylim(-0.50, 1.5)
    ax.set_title("Balanced objective", loc="left", fontweight="bold", fontsize=10)
    ax.set_xlabel("Online minus comparator\n(mean and paired 95% interval)")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27, top=0.86, wspace=0.40)
    fig.savefig(doc / "waveform-selection.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--doc", type=Path, default=DOC)
    figure(cli.parse_args().doc)
