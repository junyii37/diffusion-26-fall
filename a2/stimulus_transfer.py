"""Use the same inferred parameters to forecast two unobserved current amplitudes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import hh
from .data import generate
from .extended_evaluation import Neighbors, samples
from .extended_models import load
from .replication import SEEDS

METHODS = ("Prior", "ABC-Reg128", "MDN-5", "NPSE-32", "Student-1", "Energy-warm", "Energy-anchor")
SCALES = (0.7, 1.35)
RECORDS, DRAWS = 48, 12


def run(root, seed):
    folder = root / "extension" / f"seed-{seed}"
    nets, ckpt, _ = load(root, seed)
    with np.load(root / "replication" / f"seed-{seed}" / "full-8192" / "data.npz") as d:
        ids = ckpt["train_indices"].numpy()
        tree = Neighbors(d["x_train"][ids], d["theta_train"][ids])
    with np.load(folder / "holdout" / "data.npz") as d:
        # Disjoint from first 192 records used for predictive checks in the benchmark.
        x = d["x_test"][192 : 192 + RECORDS]
        truth = d["theta_test"][192 : 192 + RECORDS]
    out = {}
    proposals = {}
    for method in METHODS:
        torch.manual_seed(seed + 93001)
        proposals[method] = samples(method, nets, tree, x, DRAWS, np.random.default_rng(seed + 93001))
    for i, scale in enumerate(SCALES):
        current = hh.CURRENT * scale
        rng = np.random.default_rng([seed, 93002, i])
        truth_seeds = rng.integers(2**32, size=RECORDS)
        replay_seeds = rng.integers(2**32, size=(RECORDS, DRAWS))
        target = np.array(
            [hh.summarize(hh.simulate(t, s, current))[0] for t, s in zip(truth, truth_seeds)]
        )
        metrics = {}
        for method, params in proposals.items():
            counts = np.array(
                [
                    [hh.summarize(hh.simulate(t, s, current))[0] for t, s in zip(row, noise)]
                    for row, noise in zip(params, replay_seeds)
                ]
            )
            metrics[method] = dict(
                mae=float(np.abs(np.median(counts, axis=1) - target).mean()),
                exact=float(np.mean(np.median(counts, axis=1) == target)),
            )
        metrics["Persistence"] = dict(
            mae=float(np.abs(x[:, 0] - target).mean()), exact=float(np.mean(x[:, 0] == target))
        )
        out[str(scale)] = metrics
    (folder / "stimulus.json").write_text(
        json.dumps(dict(seed=seed, records=RECORDS, draws=DRAWS, metrics=out), indent=2) + "\n"
    )


def example(root, output):
    seed = SEEDS[0]
    path = root / "replication" / f"seed-{seed}" / "full-8192"
    with np.load(path / "data.npz") as d:
        i = int(np.flatnonzero(d["x_test"][:, 0] == 5)[0])
        truth, orig_seed = d["theta_test"][i], d["noise_test"][i]
    with np.load(path / "posteriors.npz") as d:
        full = d["Student-1_theta"][i]
    reference = root / "replication" / "count-reference"
    if not (reference / "data.npz").exists():
        generate(reference, 16384, 1, 1301)
    with np.load(reference / "data.npz") as d:
        count = d["theta_train"][d["x_train"][:, 0] == 5]
    unit = (full - hh.LOW) / (hh.HIGH - hh.LOW)
    centered = unit - unit.mean(0)
    _, vectors = np.linalg.eigh(np.cov(centered.T))
    axis = vectors[:, -1]
    axis *= 1 if axis[0] >= 0 else -1
    coords = centered @ axis
    # Fixed order statistics along the main axis, independent of all replay outcomes.
    ids = [int(np.argmin(abs(coords - np.quantile(coords, q)))) for q in (0.1, 0.5, 0.9)]
    params = full[ids]
    colors = ["#007b83", "#b54e24", "#6657a4"]
    fig = plt.figure(figsize=(10.8, 5.9), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1.2, 1.2])
    ax = fig.add_subplot(grid[0, 0])
    ax.scatter(*count[::8].T, s=2, c="#bbb", rasterized=True, label="Five spikes only")
    ax.scatter(*full.T, s=3, c="#12666b", label="Seven features")
    ax.set(
        xlim=(0, 80),
        ylim=(0, 15),
        title="A   Same five spikes",
        xlabel="Sodium conductance",
        ylabel="Potassium conductance",
    )
    ax.legend(fontsize=7, frameon=False)
    ax = fig.add_subplot(grid[1, 0])
    ax.scatter(*full.T, s=9, c="#b4cbcb", label="One-step posterior")
    ax.scatter(*truth, c="black", s=45, marker="x", label="Simulated truth")
    for n, (t, col) in enumerate(zip(params, colors)):
        ax.scatter(*t, s=35, c=col)
        offset = [(-12, 9), (3, -14), (11, 4)][n]
        ax.annotate(
            str(n + 1),
            t,
            xytext=offset,
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=col),
        )
    ax.set(title="B   Zoom into posterior", xlabel="Sodium conductance", ylabel="Potassium conductance")
    ax.legend(fontsize=7, frameon=False)
    rng = np.random.default_rng(9341)
    replay_seeds = rng.integers(2**32, size=24)
    results = {}
    for row, (amplitude, panel) in enumerate(((1.0, "C"), (1.35, "D"))):
        ax = fig.add_subplot(grid[row, 1:])
        current = hh.CURRENT * amplitude
        goal = hh.simulate(truth, orig_seed if row == 0 else 93200, current)
        ax.plot(hh.TIME, goal, c="black", lw=0.95, label="Observed" if row == 0 else "Simulated target")
        rows = []
        for j, (t, col) in enumerate(zip(params, colors)):
            traces = [hh.simulate(t, s, current) for s in replay_seeds]
            counts = np.array([hh.summarize(v)[0] for v in traces])
            ax.plot(hh.TIME, traces[0], c=col, lw=0.8, alpha=0.85, label=f"Candidate {j + 1}")
            rows.append(
                dict(
                    parameters=t.tolist(),
                    mean_count=float(counts.mean()),
                    count_range=[int(counts.min()), int(counts.max())],
                )
            )
        results[str(amplitude)] = dict(target_count=float(hh.summarize(goal)[0]), candidates=rows)
        ax.set(
            xlim=(0, 120),
            ylim=(-100, 65),
            xlabel="Time (ms)",
            ylabel="Voltage (mV)",
            title=f"{panel}   {'Recorded stimulus' if row == 0 else 'Held-out stronger stimulus'} ({amplitude:g}× current)",
        )
        if row == 0:
            ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper right")
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "parameter-replays.png", dpi=165)
    plt.close(fig)
    return dict(
        seed=seed,
        test_index=i,
        observed_theta=truth.tolist(),
        count_reference=len(count),
        replay_seeds=replay_seeds.tolist(),
        conditions=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.root, args.seed)
