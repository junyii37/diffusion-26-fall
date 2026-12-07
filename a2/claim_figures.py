"""Plot all registered teacher seeds and all ten fixed-current voltage examples."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .claim_recordings import DOC


def figures():
    data = json.loads((DOC / "teacher.json").read_text())
    colors = ["#146056", "#738197", "#b36b35"]
    fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.25), sharey=True, layout="constrained")
    for axis, (split, entry) in zip(ax, data.items(), strict=True):
        scores = np.array(
            [entry[k]["primary_by_seed"] for k in ("warm", "scratch", "scratch-long")]
        )
        for seed in range(5):
            axis.plot(range(3), scores[:, seed], color="#b2bcc0", lw=1, zorder=0)
        for i, v in enumerate(scores):
            axis.scatter(np.full(5, i), v, color=colors[i], s=23)
        axis.set_xticks(range(3), ["Teacher", "Scratch", "Longer scratch"])
        axis.set_title(
            "First cohort" if split == "test" else "Second cohort", loc="left"
        )
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_xlim(-0.3, 2.3)
    ax[0].set_ylabel("5 ms event Brier score (lower is better)")
    fig.savefig(DOC / "teacher-seeds.png", dpi=180)
    plt.close(fig)
    cells = [
        c
        for c in json.loads((DOC / "recordings.json").read_text())
        if c["source"] == "iSteps"
    ]
    pred = np.load(DOC / "voltage-predictions.npz")
    true = np.load(DOC / "voltage-outcomes.npz")
    fig, axes = plt.subplots(
        2, 5, figsize=(11.1, 4.8), sharex=True, sharey=True, layout="constrained"
    )
    t = np.arange(10, 480, 20)
    for ax, c in zip(axes.ravel(), cells, strict=True):
        i = next(j for j, r in enumerate(c["targets"]) if r["amp"] == 200)
        nid = c["name"]
        for values, label, color in [
            (true[nid][i], "Observed", "#192c35"),
            (pred["diffusion/" + nid][i], "One-step diffusion", "#b76833"),
            (pred["interpolation/" + nid][i], "Interpolation", "#18816d"),
        ]:
            ax.plot(t, values, color=color, label=label, lw=1.4)
        ax.set_title(
            nid.replace("2025_", "").replace("_", "/"), loc="left", fontsize=10
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xticks([0, 240, 480])
        ax.grid(axis="y", alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Time after +200 pA onset (ms)")
    fig.supylabel("Mean voltage in each 20 ms window (mV)")
    fig.savefig(DOC / "fourth-sweep.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    figures()
