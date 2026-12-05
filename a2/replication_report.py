"""Summarize the fixed three-seed experiment and draw one explanatory figure."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import hh
from .data import generate
from .evaluation import draw
from .models import load_models
from .replication import ARMS, SEEDS


def interval_stats(draws, truth):
    low, high = np.quantile(draws, [0.05, 0.95], axis=1)
    return (low <= truth) & (truth <= high), (high - low) / (hh.HIGH - hh.LOW)


def paired_difference(per_seed):
    """Resample matched test records within each fixed trained seed."""
    differences = np.stack(per_seed)
    rng = np.random.default_rng(2301)
    replicates = []
    for rows in differences:
        ids = rng.integers(len(rows), size=(2000, len(rows)))
        replicates.append(rows[ids].mean(1))
    return dict(mean=differences.mean((0, 1)).tolist(),
                interval95=np.quantile(np.mean(replicates, axis=0), [.025, .975], axis=0).tolist())


def summarize(root):
    per_seed, audit, widths, covered = {}, {}, {}, {}
    correlation_differences = {"NPSE-1": [], "NPSE-4": [], "Student-1": []}
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        audit[seed] = json.loads((folder / "interval-audit/metrics.json").read_text())
        per_seed[seed] = {}
        for arm, _, _ in ARMS:
            path = folder / arm
            info = json.loads((path / "results.json").read_text())
            per_seed[seed][arm] = info["methods"]
            with np.load(path / "data.npz") as data, np.load(path / "posteriors.npz") as posterior:
                truth = data["theta_test"]
                if arm == ARMS[0][0]:
                    paired_truth = truth
                    paired_features = data["x_test"]
                else:
                    np.testing.assert_array_equal(truth, paired_truth)
                    np.testing.assert_array_equal(data["x_test"], paired_features)
                hit, width = interval_stats(posterior["NPSE-32_theta"], truth)
                np.testing.assert_allclose(hit.mean(0), info["methods"]["NPSE-32"]["coverage"][2])
                covered[seed, arm], widths[seed, arm] = hit.astype(float), width
                if arm == "full-8192":
                    for method, deltas in correlation_differences.items():
                        deltas.append(np.abs(posterior[f"{method}_corr"] - posterior["NPSE-32_corr"]))
    changes = {}
    for baseline in ["full-2048", "spikes-8192"]:
        changes[f"full-8192_minus_{baseline}"] = {
            name: paired_difference([values[s, "full-8192"] - values[s, baseline] for s in SEEDS])
            for name, values in [("width_prior_fraction", widths), ("coverage90", covered)]}
    correlation = {}
    for method, deltas in correlation_differences.items():
        delta = np.concatenate(deltas)
        finite = delta[np.isfinite(delta)]
        correlation[method] = dict(records=len(finite), median=float(np.median(finite)),
                                   percentile90=float(np.quantile(finite, 0.9)))
    return dict(fit_seeds=SEEDS, test_per_seed=len(paired_truth), draws=info["draws"],
                levels=info["interval_levels"], methods_by_seed=per_seed,
                teacher_paired_differences=changes, absolute_corr_gap_vs_teacher=correlation,
                fresh_interval_audits=audit)


def timing(root):
    torch.set_num_threads(1)
    rng = np.random.default_rng(1205)
    methods = ("NPE", "NPSE-1", "NPSE-4", "NPSE-32", "Student-1")
    elapsed = {m: [] for m in methods}
    for seed in SEEDS:
        folder = root / f"seed-{seed}/full-8192"
        nets, _ = load_models(folder)
        with np.load(folder / "data.npz") as data:
            contexts = data["x_test"][:32]
        for method in methods:
            draw(method, nets, contexts[0], 256)
        for x in contexts:
            draw_seed = int(rng.integers(2**32))
            for method in rng.permutation(methods):
                torch.manual_seed(draw_seed)
                start = perf_counter()
                draw(method, nets, x, 256)
                elapsed[method].append(1000 * (perf_counter() - start))
    return dict(observations=32 * len(SEEDS), draws=256, threads=1,
                median_ms={m: float(np.median(times)) for m, times in elapsed.items()})


def illustration(root, output):
    bank = root / "count-reference"
    if not (bank / "data.npz").exists():
        generate(bank, 16384, 1, 1301)
    full = root / f"seed-{SEEDS[0]}/full-8192"
    with np.load(bank / "data.npz") as ref, np.load(full / "data.npz") as test:
        counts = ref["x_train"][:, 0].astype(int)
        mode = int(np.bincount(counts).argmax())
        accepted = ref["theta_train"][counts == mode]
        examples = []
        for data, split, target in [(test, "test", .25), (ref, "train", .75)]:
            params = data[f"theta_{split}"]
            candidates = np.flatnonzero(data[f"x_{split}"][:, 0] == mode)
            unit = (params[candidates] - hh.LOW) / (hh.HIGH - hh.LOW)
            idx = candidates[np.argmin(((unit - target)**2).sum(1))]
            theta = params[idx]
            v = hh.simulate(theta, data[f"noise_{split}"][idx])
            assert hh.summarize(v)[0] == mode
            examples.append((int(idx), theta, v))
        sample_count = len(counts)
    with np.load(full / "posteriors.npz") as post:
        detailed = post["NPSE-32_theta"][examples[0][0]]
    from matplotlib import font_manager
    use_chinese = "Noto Sans CJK JP" in font_manager.get_font_names()
    if use_chinese:
        plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    fig, (wave, joint) = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    colors = ["#176579", "#c35e27"]
    for label, (_, theta, v), color in zip("AB", examples, colors):
        key = (f"{label}   钠 {theta[0]:.1f}，钾 {theta[1]:.1f}" if use_chinese
               else f"{label}   Na {theta[0]:.1f}, K {theta[1]:.1f}")
        wave.plot(hh.TIME, v, color=color, lw=1.2, label=key)
    wave.set(title=f"两组电导都能让神经元放电 {mode} 次" if use_chinese else f"Two records with {mode} spikes",
             xlabel="时间（ms）" if use_chinese else "Time (ms)",
             ylabel="膜电压（mV）" if use_chinese else "Membrane voltage (mV)")
    wave.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
    joint.scatter(*accepted[::8].T, s=6, color="#a6afb0", alpha=.55, linewidths=0,
                  label=f"仿真中产生 {mode} 次放电的电导" if use_chinese else f"Simulations with {mode} spikes")
    joint.scatter(*detailed.T, s=8, color=colors[0], alpha=.55, linewidths=0,
                  label="用 A 的七项电压特征推断的电导" if use_chinese else "NPSE given all features of A")
    for label, (_, theta, _), color in zip("AB", examples, colors):
        joint.plot(*theta, marker="x", color="#151515", ms=7)
        joint.annotate(label, theta, xytext=(5, 5), textcoords="offset points", fontsize=9)
    joint.set(title="加入波形特征后，模型缩小了电导范围" if use_chinese else "Conductances inferred from the observations",
              xlabel="钠电导（mS/cm²）" if use_chinese else "Sodium conductance (mS/cm²)",
              ylabel="钾电导（mS/cm²）" if use_chinese else "Potassium conductance (mS/cm²)",
              xlim=(hh.LOW[0], hh.HIGH[0]), ylim=(hh.LOW[1], hh.HIGH[1]))
    joint.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.18))
    for ax in [wave, joint]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return dict(reference_seed=1301, size=sample_count, most_common_count=mode,
                matching_simulations=len(accepted), width90_prior_fraction=(
                    np.ptp(np.quantile(accepted, [.05, .95], axis=0), axis=0) / (hh.HIGH - hh.LOW)).tolist(),
                examples=[dict(row=i, theta=p.tolist()) for i, p, _ in examples])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--output", type=Path, default=Path("docs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = summarize(args.root)
    results["isolated_cpu_timing"] = timing(args.root)
    results["count_reference"] = illustration(args.root, args.output / "five-spikes.png")
    results["allen"] = json.loads((args.root / "allen.json").read_text())
    (args.output / "replication.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
