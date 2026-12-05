"""Combine completed seed runs into paper tables, paired estimates and figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .allen_forecast import HIGH, LOW
from .allen_forecast import NAMES as PARAMETERS
from .consistency import NAMES
from .extended_evaluation import METHODS
from .replication import SEEDS
from .stimulus_transfer import example

ORDER = (*METHODS, *NAMES)
BLUE, TEAL, ORANGE = "#3c6680", "#007970", "#b15028"


def read(path):
    return json.loads(path.read_text())


def color(k):
    if k.startswith("Energy"):
        return TEAL
    if k in ("Student-1", "NPSE-32"):
        return ORANGE
    return BLUE


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def average(rows, key):
    return np.mean([r[key] for r in rows], axis=0)


def paired_intervals(seed_rows):
    comparisons = {}
    rng = np.random.default_rng(8877)
    indices = rng.integers(192, size=(4000, len(SEEDS), 192))
    for name, ref in [
        ("Energy-warm", "Student-1"),
        ("Energy-warm", "Energy-scratch"),
        ("Energy-anchor", "Energy-warm"),
        ("Energy-warm", "MDN-5"),
        ("Energy-warm", "FMPE-32"),
        ("Energy-warm", "CMPE-4"),
    ]:
        delta = np.stack([a[name + "_energy"] - a[ref + "_energy"] for a in seed_rows])
        boot = delta[np.arange(len(SEEDS))[None, :, None], indices].mean((1, 2))
        comparisons[name + " minus " + ref] = dict(
            mean=float(delta.mean()),
            by_seed=delta.mean(1).tolist(),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return comparisons


def benchmark_figure(rows, raw, timings, dest):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 6.6), sharey=True, layout="constrained")
    for i, row in enumerate(rows):
        method = row["method"]
        for ax, values in zip(
            axes,
            (
                [100 * r["methods"][method]["c2st"]["all"]["accuracy"] for r in raw],
                [t[method] for t in timings],
            ),
        ):
            ax.plot([min(values), max(values)], [i, i], c=color(method), lw=1.2)
            ax.scatter(values, [i] * len(values), s=14, c=color(method), alpha=0.64)
    axes[0].set(
        yticks=np.arange(len(rows)),
        yticklabels=[r["method"] for r in rows],
        xlabel="Joint C2ST accuracy (%)",
        title="A   Distinguish simulated and model pairs",
    )
    axes[0].invert_yaxis()
    axes[0].axvline(50, ls=":", c="#888")
    axes[1].set(
        xscale="log",
        xlabel="Median latency per record (ms, log scale)",
        title="B   Generate 256 parameter draws",
    )
    fig.suptitle("One point per training seed", fontsize=13)
    finish(fig, dest / "hh-benchmark.png")


def analytic_figure(path, dest):
    with np.load(path / "example.npz") as f:
        data = {k: f[k] for k in f.files}
    with np.load(path / "example-consistency.npz") as f:
        data.update({k: f[k] for k in NAMES})
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.7), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(
        axes.flat, ("Exact-vs-exact", "Gaussian", "MDN-5", "CMPE-4", "Student-1", "Energy-warm")
    ):
        ax.scatter(*data["reference"].T, s=9, c="#c5c5c5", alpha=0.65, label="Exact posterior")
        ax.scatter(*data[name].T, s=8, c=color(name), alpha=0.6, label="Sample")
        ax.set_title(name if name != "Exact-vs-exact" else "Independent exact draws", fontsize=10)
        ax.set(xlim=(-3.1, 3.1), ylim=(-1.65, 1.65))
    for ax in axes[:, 0]:
        ax.set_ylabel("Parameter 2")
    for ax in axes[-1]:
        ax.set_xlabel("Parameter 1")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"Two explanations of one observation   ·   x = ({data['obs'][0]:.2f}, {data['obs'][1]:.2f})",
        fontsize=12,
    )
    finish(fig, dest / "analytic-modes.png")


def cohort_figure(cells, dest):
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    indices = np.arange(len(cells))
    target = np.array([c["late"][0] for c in cells])
    ax.scatter(indices, target, marker="x", s=44, c="black", label="Observed", zorder=5)
    ax.scatter(
        indices - 0.22, [c["early"][0] for c in cells], marker="s", s=26, c=BLUE, label="Persistence"
    )
    ax.scatter(
        indices + 0.22,
        [c["predictions"]["ABC-32"][0][1] for c in cells],
        marker="^",
        s=30,
        c=ORANGE,
        label="ABC median",
    )
    ax.scatter(
        indices + 0.1,
        [c["predictions"]["Energy-71"][0][1] for c in cells],
        marker="D",
        s=22,
        facecolors="none",
        edgecolors="#7c50a3",
        label="Refined student median (seed 71)",
        zorder=6,
    )
    # Illustrate one seed; all three are quantified in the tables.
    q = np.array([c["predictions"]["NPSE-71"][0] for c in cells])
    ax.errorbar(
        indices,
        q[:, 1],
        yerr=np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 1])),
        fmt="o",
        ms=4,
        c=TEAL,
        capsize=3,
        label="NPSE median and 90% interval (seed 71)",
    )
    ax.set(
        xticks=indices,
        xticklabels=[str(c["cell"]) for c in cells],
        xlabel="Allen specimen ID",
        ylabel="Spikes in held-out half",
        title="Forecasting the second half of ten recorded stimuli",
    )
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27))
    finish(fig, dest / "allen-cohort.png")


def real_geometry(folder, cells, dest):
    widths, correlations = [], []
    rows = []
    for cell in cells:
        per_seed = []
        for seed in SEEDS:
            with np.load(folder / f"student-{seed}" / f"{cell['cell']}.npz") as f:
                draws = f["theta_Energy"]
            width = np.ptp(np.quantile(draws, [0.05, 0.95], axis=0), axis=0) / (HIGH - LOW)
            corr = np.corrcoef(draws.T)
            rows.append(
                dict(
                    cell=cell["cell"],
                    seed=seed,
                    **dict(zip(PARAMETERS, width, strict=True)),
                    rho_na_k=corr[0, 1],
                )
            )
            per_seed.append((width, corr))
        widths.append(np.median([w for w, _ in per_seed], axis=0))
        correlations.append(np.median([c for _, c in per_seed], axis=0))
    save_csv(dest / "parameter-widths.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    img = axes[0].imshow(widths, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axes[0].set(
        title="A   Width of central 90% interval",
        yticks=np.arange(len(cells)),
        yticklabels=[str(c["cell"]) for c in cells],
    )
    fig.colorbar(img, ax=axes[0], shrink=0.77, label="Fraction of prior range")
    corr = np.median(correlations, axis=0)
    img = axes[1].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[1].set(
        title="B   Median within-record correlation",
        yticks=np.arange(len(PARAMETERS)),
        yticklabels=PARAMETERS,
    )
    fig.colorbar(img, ax=axes[1], shrink=0.77, label="Pearson correlation")
    for ax in axes:
        ax.set_xticks(np.arange(len(PARAMETERS)), PARAMETERS, rotation=40, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    finish(fig, dest / "allen-parameters.png")
    return dict(
        parameter_order=PARAMETERS,
        median_width=np.median(widths, axis=0).tolist(),
        median_correlation=corr.tolist(),
        cell_order=[c["cell"] for c in cells],
    )


def finish(fig, dest):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest, dpi=165)
    plt.close(fig)


def collect(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    full, times, analytic, stimulus, energy = [], [], [], [], []
    for seed in SEEDS:
        ext = root / "extension" / f"seed-{seed}"
        a = root / "analytic" / "extension" / f"seed-{seed}"
        raw = read(ext / "metrics.json")
        cmpe = read(ext / "metrics-consistency.json")
        raw["methods"].update(cmpe["methods"])
        raw["fit_seconds"]["CMPE"] = cmpe["fit_seconds"]["CMPE"]
        full.append(raw)
        times.append(read(ext / "timing.json"))
        ar = read(a / "analytic.json")
        ar["methods"].update(read(a / "analytic-consistency.json")["methods"])
        analytic.append(ar)
        stimulus.append(read(ext / "stimulus.json"))
        paired = {}
        for name in ("paired.npz", "paired-consistency.npz"):
            with np.load(ext / name) as f:
                paired.update({k: f[k] for k in f.files})
        energy.append(paired)
    rows = []
    for name in ORDER:
        obs = [r["methods"][name] for r in full]
        cover = average(obs, "coverage90")
        width = average(obs, "width90")
        rows.append(
            dict(
                method=name,
                c2st_pct=np.mean([v["c2st"]["all"]["accuracy"] for v in obs]) * 100,
                energy=average(obs, "energy"),
                coverage_na=cover[0],
                coverage_k=cover[1],
                width_na=width[0],
                width_k=width[1],
                count_mae=average(obs, "ppc_count_mae"),
                feature_rmse=average(obs, "ppc_feature_rmse"),
                ms=np.median([t[name] for t in times]),
            )
        )
    arows = []
    for name in (*ORDER, "Exact-vs-exact"):
        obs = [a["methods"][name] for a in analytic]
        arows.append(
            dict(
                method=name,
                **{k: average(obs, k) for k in ["sliced_w1", "abs_mode_mass_error", "gap_mass_error"]},
            )
        )
    cohort = read(root / "allen-cohort" / "metrics.json")
    crows = []
    cells = cohort["cells"]
    audits = {}
    for seed in SEEDS:
        eight = read(root / "allen-cohort" / f"student-{seed}" / "metrics.json")
        audits[seed] = dict(
            audit=eight["audit"], n=eight["audit_n"], best_epoch=eight["energy_best_epoch"]
        )
        for orig, new in zip(cells, eight["cells"], strict=True):
            if orig["cell"] != new["cell"] or orig["late"] != new["late"]:
                raise ValueError("Mismatched held segment")
            orig["predictions"].update(
                {f"{name}-{seed}": value for name, value in new["predictions"].items()}
            )
    cohort["synthetic_audit_by_seed"] = audits
    for name in cells[0]["predictions"]:
        pred = np.array([c["predictions"][name] for c in cells])
        y = np.array([c["late"] for c in cells])
        err = np.abs(pred[:, :, 1] - y).mean(0)
        crows.append(
            dict(
                method=name,
                count_mae=err[0],
                voltage_mae=err[1],
                voltage_sd_mae=err[2],
                cells_exact_count=int((pred[:, 0, 1] == y[:, 0]).sum()),
                cells_in_count90=int(((pred[:, 0, 0] <= y[:, 0]) & (y[:, 0] <= pred[:, 0, 2])).sum()),
            )
        )
    cohort["real_geometry"] = real_geometry(root / "allen-cohort", cells, dest)
    save_csv(dest / "hh.csv", rows)
    save_csv(dest / "analytic.csv", arows)
    save_csv(dest / "allen.csv", crows)
    result = dict(
        hh=full,
        timing=times,
        analytic=analytic,
        stimulus_transfer=stimulus,
        allen=cohort,
        energy_paired=paired_intervals(energy),
        representative_record=example(root, dest),
    )
    (dest / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    benchmark_figure(rows, full, times, dest)
    analytic_figure(root / "analytic" / "extension" / f"seed-{SEEDS[0]}", dest)
    cohort_figure(cells, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/extended"))
    args = parser.parse_args()
    collect(args.root, args.output)
