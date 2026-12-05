"""Prior-predictive calibration, posterior geometry, replay and sampling latency."""
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import hh
from .data import condition
from .models import load_models, to_conductance, transport

LEVELS = np.array([0.50, 0.80, 0.90, 0.95])


@torch.no_grad()
def draw(method, nets, context, n):
    x = torch.as_tensor(context, dtype=torch.float32).reshape(1, -1)
    if method == "NPE":
        z = nets["flow"].sample((n,), condition=x)[:, 0]
    else:
        noise = torch.randn(n, 2)
        if method == "Prior":
            z = noise
        elif method == "Student-1":
            z = nets["student"](noise, x)
        else:
            steps = int(method.removeprefix("NPSE-"))
            z = transport(nets["score"], noise, x, steps)
    return to_conductance(z).numpy()


def replay(samples, seeds):
    features = np.empty((*seeds.shape, len(hh.FEATURES)))
    example = []
    for i, row in enumerate(seeds):
        for j, seed in enumerate(row):
            voltage = hh.simulate(samples[i, j], seed)
            features[i, j] = hh.summarize(voltage)
            if i == 0:
                example.append(voltage)
    return features, np.stack(example)


def diagnose(samples, truth, pred_x, obs_x, scale):
    bounds = np.quantile(samples, np.r_[(1 - LEVELS) / 2, (1 + LEVELS) / 2], axis=1)
    lower, upper = np.split(bounds, 2)
    covered = (lower <= truth) & (truth <= upper)
    widths = (upper - lower) / (hh.HIGH - hh.LOW)
    differences = pred_x - obs_x[:, None, :]
    ranks = (samples < truth[:, None, :]).sum(axis=1)
    centered = samples - samples.mean(axis=1, keepdims=True)
    norms = np.sqrt((centered**2).sum(axis=1).prod(axis=-1))
    corr = np.divide(centered.prod(axis=-1).sum(axis=1), norms,
                     out=np.full(len(norms), np.nan), where=norms > 0)
    return dict(coverage=covered.mean(axis=1).tolist(), width90_prior_fraction=widths[2].mean(0).tolist(),
                ppc_spike_mae=float(np.abs(differences[:, :, 0]).mean()),
                ppc_standardized_rmse=float(np.sqrt(np.mean((differences / scale)**2)))), ranks, corr


def plot(path, methods, teacher, samples, traces, observed, truth, metrics):
    colors = {"Prior": "#777777", "NPE": "#286781", teacher: "#3d5b9e", "Student-1": "#bc562e"}
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.6), layout="constrained")
    points = np.vstack((samples[teacher][0], samples["Student-1"][0], truth))
    pad = np.maximum(np.ptp(points, axis=0) * 0.08, 0.01 * (hh.HIGH - hh.LOW))
    limits = np.stack((np.maximum(hh.LOW, points.min(0) - pad),
                       np.minimum(hh.HIGH, points.max(0) + pad)), axis=-1)
    for ax, method in zip(axes[0], (teacher, "Student-1")):
        ax.scatter(*samples[method][0].T, s=12, alpha=0.5, color=colors[method], edgecolors="none")
        ax.scatter(*truth, s=65, marker="x", c="black", label="Simulated truth")
        ax.set(xlim=limits[0], ylim=limits[1],
               xlabel="Sodium conductance (mS/cm²)", ylabel="Potassium conductance (mS/cm²)",
               title=f"{method}  ·  held-out record 0")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1, 0]
    ax.plot(hh.TIME, observed, color="#222222", lw=1.2, label="Observed")
    ax.plot(hh.TIME, traces[0], color=colors["Student-1"], lw=1.0, alpha=0.85, label="Student replay")
    ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)", title="One posterior predictive draw")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], ls=":", color="#666666")
    for method in methods:
        if method in colors and method != "Prior":
            mean_coverage = np.mean(metrics[method]["coverage"], axis=1)
            ax.plot(LEVELS, mean_coverage, "-o", lw=1.5, ms=3, label=method, color=colors[method])
    ax.set(xlim=(0.45, 1), ylim=(0, 1.03), xlabel="Nominal interval probability",
           ylabel="Coverage (mean of two marginals)", title="Calibration across held-out records")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path / "diagnostics.png", dpi=150)
    plt.close(fig)


def evaluate(path, n, ppc_n, seed, refinement_steps=None):
    with np.load(path / "data.npz") as data:
        x, truth = data["x_test"], data["theta_test"]
        observed = hh.simulate(truth[0], data["noise_test"][0])
        data_seed = int(data["seed"])
        train_x = data["x_train"]
    nets, ckpt = load_models(path)
    observation = ckpt.get("observation", "full")
    contexts = condition(x, observation)
    scale = np.maximum(train_x[ckpt["train_indices"].numpy()].std(axis=0), 1e-8)
    rng = np.random.default_rng([seed, 841])
    noise_seeds = rng.integers(0, 2**32, (len(x), ppc_n), dtype=np.uint32)
    draw_seeds = rng.integers(0, 2**32, len(x))
    teacher = f"NPSE-{ckpt['teacher_steps']}"
    budgets = [1, 4, ckpt["teacher_steps"]]
    if refinement_steps is not None:
        budgets.append(refinement_steps)
    methods = ["Prior", "NPE", *(f"NPSE-{k}" for k in dict.fromkeys(budgets)), "Student-1"]
    metrics, samples, arrays = {}, {}, {}
    for method in methods:
        draw(method, nets, contexts[0], n)  # per-method warm-up outside the timing loop
        batch = []
        latencies = []
        for context, draw_seed in zip(contexts, draw_seeds):
            torch.manual_seed(int(draw_seed))  # same Gaussian draws for teacher, coarse ODE and student
            start = perf_counter()
            batch.append(draw(method, nets, context, n))
            latencies.append(1000 * (perf_counter() - start))
        draws = np.stack(batch)
        if not np.isfinite(draws).all() or (draws < hh.LOW).any() or (draws > hh.HIGH).any():
            raise ValueError(f"Invalid posterior samples from {method}")
        samples[method] = draws
        pred_x, example = replay(draws, noise_seeds)
        stats, ranks, corr = diagnose(draws, truth, pred_x, x, scale)
        stats["median_ms_per_record"] = float(np.median(latencies))
        metrics[method] = stats
        arrays.update({f"{method}_theta": draws, f"{method}_sbc_ranks": ranks,
                       f"{method}_corr": corr, f"{method}_ppc_x": pred_x,
                       f"{method}_latency_ms": latencies})
        if method == "Student-1":
            student_traces = example
    np.savez_compressed(path / "posteriors.npz", **arrays, ppc_noise=noise_seeds, draw_seeds=draw_seeds)
    result = dict(train_pool=len(train_x), train_rows=len(ckpt["train_indices"]),
                  test_records=len(x), draws=n, ppc_draws=ppc_n, interval_levels=LEVELS.tolist(),
                  parameter_order=hh.PARAMETERS, data_seed=data_seed, data_sha256=ckpt["data_sha256"],
                  fit_seed=ckpt["seed"], observation=observation,
                  eval_seed=seed, teacher_steps=ckpt["teacher_steps"], epochs_cap=ckpt["epochs_cap"],
                  training_seconds=ckpt["training_seconds"], student_val_mse=ckpt["student_val_mse"],
                  methods=metrics)
    (path / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(path, methods, teacher, samples, student_traces, observed, truth[0], metrics)
    print(path / "results.json")
