"""Aggregate test cases across fixed training seeds and draw the joint inference figure."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .frontier_replication import bootstrap_means
from .joint_input_data import ART, DOC, NAMES, RECORD_DT, RUN, physical, recording
from .joint_input_eval import bank, sample_voltage
from .joint_input_fit import SEEDS, digest


def fingerprint(archive):
    h = hashlib.sha256()
    for key in sorted(archive):
        arr = np.ascontiguousarray(archive[key])
        h.update(f"{key} {arr.dtype.str} {arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def freeze(root, art, doc):
    doc.mkdir(parents=True, exist_ok=True)
    info = {
        "training": {s: fingerprint(bank(root / f"{s}.npz")) for s in ("train", "valid")},
        "models": {str(s): digest(art / f"joint-{s}.pt") for s in SEEDS},
    }
    (doc / "freeze.json").write_text(json.dumps(info, indent=2) + "\n")


def contrast(a, b):
    # Each independent test record is drawn once per bootstrap, retaining all training seeds.
    diff = (a - b).mean(axis=0)
    if diff.ndim == 2:
        diff = diff.mean(axis=1)
    lo, hi = np.quantile(bootstrap_means(diff, 10000), [0.025, 0.975])
    return {"difference": float(diff.mean()), "ci95": [float(lo), float(hi)]}


def aggregate(root, art, doc):
    by_seed = [bank(root / f"eval-{s}.npz") for s in SEEDS]
    if any(set(r) != set(by_seed[0]) for r in by_seed):
        raise ValueError("Incomplete training-seed results")
    arrays = {k: np.stack([r[k] for r in by_seed]) for k in by_seed[0]}
    report = {
        "training_seeds": list(SEEDS),
        "parameters": list(NAMES),
        "derived_rate_order": ["net early", "net late", "total early", "total late"],
        "data_sha256": {
            s: fingerprint(bank(root / f"{s}.npz")) for s in ("train", "valid", "test", "shift")
        },
    }
    for split in ("test", "shift", "probe"):
        rows = {}
        for k, v in arrays.items():
            path = k.split("/")
            if len(path) != 3 or path[0] != split or path[2] == "counts":
                continue
            name, metric = path[1:]
            row = rows.setdefault(name, {})
            row[metric] = v.mean(axis=(0, 1)).tolist()
            if metric.endswith("energy"):
                row[metric + "_by_seed"] = v.mean(axis=1).tolist()
        report[split] = rows
    c = {}
    s = "test/one-step/joint_energy"
    for name in ("prior", "abc", "adjusted-abc", "flow", "teacher", "scratch"):
        c["one-step minus " + name] = contrast(arrays[s], arrays[f"test/{name}/joint_energy"])
    c["spikes-only minus scratch"] = contrast(
        arrays["test/spikes-only/joint_energy"], arrays["test/scratch/joint_energy"]
    )
    c["known-rates minus blind-cell (cell energy)"] = contrast(
        arrays["test/known-rates/cell_energy"], arrays["test/blind-cell/cell_energy"]
    )
    for name in ("one-step", "flow", "adjusted-abc", "scratch"):
        c[f"{name} shift minus matched"] = contrast(
            arrays[f"shift/{name}/joint_energy"], arrays[f"test/{name}/joint_energy"]
        )
    for name in ("prior", "flow", "adjusted-abc", "known-rates"):
        c[f"one-step probe MAE minus {name}"] = contrast(
            arrays["probe/one-step/ae"], arrays[f"probe/{name}/ae"]
        )
    for metric, selection in (("net", slice(0, 2)), ("total", slice(2, 4))):
        c[f"one-step minus prior ({metric} rate MAE)"] = contrast(
            arrays["test/one-step/rates_ae"][:, :, selection],
            arrays["test/prior/rates_ae"][:, :, selection],
        )
    report["paired_contrasts"] = c
    if not np.array_equal(arrays["test/unit"], arrays["shift/unit"]):
        raise ValueError("Kinetic assay must use the same parameter vectors")
    report["paired_counterexample"] = {
        "cases": arrays["paired/ids"].shape[1],
        "shared_events_range": [
            int(arrays["paired/shared_events"].min()),
            int(arrays["paired/shared_events"].max()),
        ],
        "largest_voltage_difference_mV": float(arrays["paired/max_mV"].max()),
    }
    report["intervention_true_count_range"] = [
        int(arrays["probe/truth"].min()),
        int(arrays["probe/truth"].max()),
    ]
    doc.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(doc / "scores.npz", **arrays)
    (doc / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, bank(root / "test.npz"), arrays["paired/ids"][0, 0], art, doc)


def plot(report, test, i, art, doc):
    fig, ax = plt.subplots(2, 2, figsize=(10.4, 6.9), layout="constrained")
    blue, gray, rust = "#175481", "#858b90", "#a54729"
    p = report["test"]
    names = ["prior", "abc", "adjusted-abc", "flow", "teacher", "scratch", "one-step"]
    ax[0, 0].barh(
        [
            "Prior",
            "ABC",
            "Adjusted ABC",
            "Flow",
            "32-step diffusion",
            "From scratch",
            "One-step diffusion",
        ],
        [p[k]["joint_energy"] for k in names],
        color=[gray, gray, gray, gray, gray, gray, blue],
    )
    ax[0, 0].set(
        xlabel="Joint energy score (lower is better)",
        title="A   Joint inference across 1,024 traces",
    )
    ax[0, 0].invert_yaxis()
    categories = ["E early", "I early", "E late", "I late", "Net rate", "Total rate"]
    for name, offset, color, label in (
        ("prior", -0.18, gray, "Prior"),
        ("one-step", 0.18, blue, "One-step"),
    ):
        rates = p[name]["rates_ae"]
        ax[0, 1].bar(
            np.arange(6) + offset,
            [*p[name]["ae"][3:], np.mean(rates[:2]), np.mean(rates[2:])],
            width=0.36,
            color=color,
            label=label,
        )
    ax[0, 1].set(
        xticks=np.arange(6),
        xticklabels=categories,
        ylabel="Mean absolute error (events/s)",
        title="B   Recovering the hidden input",
    )
    ax[0, 1].tick_params(axis="x", labelrotation=20)
    ax[0, 1].legend(frameon=False)
    cell = physical(test["unit"][i])
    v1, v2, _ = recording(test["unit"][i], int(test["seeds"][i]), common_rate=200)
    np.save(doc / "example-voltage.npy", v1)
    ax[1, 0].plot(np.arange(len(v1)) * RECORD_DT, v1, lw=1.5, color=gray, label="Independent input")
    ax[1, 0].plot(
        np.arange(len(v2)) * RECORD_DT, v2, lw=0.8, ls="--", color=blue, label="With shared events"
    )
    ax[1, 0].set(xlabel="Time (ms)", ylabel="Voltage (mV)", title="C   One paired input example")
    ax[1, 0].legend(frameon=False, fontsize=8)
    pred = sample_voltage(v1, art)
    a = ax[1, 1]
    a.scatter(
        pred[:, 3],
        pred[:, 4],
        s=9,
        color=blue,
        alpha=0.42,
        label="Posterior (independent-input model)",
    )
    a.plot([cell[3], cell[3] + 200], [cell[4], cell[4] + 200], color=rust, lw=1)
    a.scatter(cell[3], cell[4], marker="x", s=64, color=rust, label="Independent input truth")
    a.scatter(
        cell[3] + 200, cell[4] + 200, marker="+", s=82, color=rust, label="Shared input truth"
    )
    a.set(
        xlim=(160, 1040),
        ylim=(160, 1040),
        xlabel="Early excitation rate (events/s)",
        ylabel="Early inhibition rate (events/s)",
        title="D   Two rate pairs, exactly the same voltage",
    )
    a.legend(frameon=False, fontsize=7)
    for panel in ax.flat:
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(doc / "joint-input.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "aggregate"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    args = cli.parse_args()
    import torch

    torch.set_num_threads(1)
    (freeze if args.mode == "freeze" else aggregate)(args.run, args.artifacts, args.doc)
