"""Plot observed and predicted first-spike probabilities on the same real sweeps."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cross_wave_data import BOUNDS, DOC, SHORT


def figure():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    true = np.load(DOC / "time-outcomes.npz")
    frozen = np.load(DOC / "time-forecasts.npz")
    gain = np.load(DOC / "gain-forecasts.npz")
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 3.45), sharey=True, layout="constrained"
    )
    for ax, fam in zip(axes, SHORT, strict=True):
        duration = BOUNDS[fam][1] - BOUNDS[fam][0]
        t = np.arange(0, duration + 4, 0.25)
        for name, color, line in [
            ("Recorded", "#172731", "-"),
            ("One-step diffusion", "#bc6332", "-"),
            ("Diffusion, three-trace gain", "#ad5930", "--"),
            ("Direct + residuals", "#22786d", "-"),
        ]:
            curves = []
            for c in cells:
                ix = np.array([r["family"] == fam for r in c["targets"]])
                if not ix.any():
                    continue
                id_ = c["cell"]
                if name == "Recorded":
                    lat = true[id_][ix, 1, None]
                elif name == "One-step diffusion":
                    lat = frozen["diffusion/" + id_][ix]
                elif name == "Diffusion, three-trace gain":
                    lat = gain["diffusion/" + id_][ix]
                else:
                    lat = frozen["point-residual/" + id_][ix]
                curves.append((lat[:, :, None] <= t).mean((0, 1)))
            ax.plot(t, np.mean(curves, axis=0), color=color, ls=line, label=name, lw=2)
        ax.axvline(duration, ls=":", color="#7a8489", lw=1)
        ax.set_title(f"{duration:g} ms pulse", loc="left")
        ax.set_xlim(0, duration + 4)
        ax.set_ylim(-0.025, 1.04)
        ax.set_xlabel("Time after pulse onset (ms)")
        ax.grid(axis="y", alpha=0.16)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Fraction with a first spike")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(DOC / "first-spike.png", dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    figure()
