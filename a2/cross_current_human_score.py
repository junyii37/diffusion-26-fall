"""Score UHN blind forecasts, audit donor groups and evaluate first-peak timing."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .cross_current_fit import SEEDS
from .cross_current_human import DEST, peak_delay, records
from .cross_current_score import write_json

META_REV = "4d96fd5fc31438c5110c0521b53012f1e7d6c6e6"
META_URL = f"https://raw.githubusercontent.com/derekhoward/nwb_conversion/{META_REV}/data/processed/meta/metadata.csv"
META_SHA = "84ea74e9c46d847c4f3f30ba1c5398f69c603f14e86f5add96951f054d843a1b"
METHODS = (
    "linear",
    "power",
    "donor",
    "counts-only",
    "donor-guided",
    "ABC-counts",
    "ABC-guided",
)


def verify_groups(root, cells):
    path = root / "human-author-metadata.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(META_URL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != META_SHA:
        raise ValueError("Unexpected author metadata digest")
    if not path.exists():
        path.write_bytes(data)
    rows = [r for r in csv.DictReader(io.StringIO(data.decode())) if r["Data Type"] == "Human"]
    by_file = {r["file_id"]: r for r in rows}
    assert len(by_file) == len(rows)
    passed = {}
    for c in cells:
        source_id = c["record"].split("-", 1)[1]
        if by_file[source_id]["subject_id"] != c["group"]:
            raise ValueError(f"Original author and external extractor group mismatch: {source_id}")
        passed[c["asset"]] = by_file[source_id]["QC_pass"] == "True"
    return passed


def collect(root, dest):
    cells = records(root)
    original_qc = verify_groups(root, cells)
    predictions, timing, selected = [], [], []
    for c in cells:
        x = c["x"]
        for seed in SEEDS:
            path = root / "human-forecasts" / f"{c['asset']}-{seed}.json"
            f = json.loads(path.read_text())
            assert f["asset"] == c["asset"] and f["seed"] == seed
            np.testing.assert_array_equal(f["input_x"], x / x.max())
            np.testing.assert_array_equal(f["anchor_index"], c["cal"])
            np.testing.assert_array_equal(f["observed"], c["count"][c["cal"]] / c["duration"])
            assert set(f["predictions"]) == set(METHODS)
            info = {
                "asset": c["asset"],
                "group": c["group"],
                "duration": c["duration"],
                "seed": seed,
                "original_qc": original_qc[c["asset"]],
            }
            for i, amp in enumerate(x):
                role = "anchor" if i in c["cal"] else "upper" if i > c["cal"][-1] else "interior"
                predictions.append(
                    dict(
                        **info,
                        amp=int(amp),
                        role=role,
                        count=c["count"][i],
                        target=c["count"][i] / c["duration"],
                        **{k: f["predictions"][k][i] for k in METHODS},
                    )
                )
            for method, theta in f["unit_parameters"].items():
                for rank, unit in enumerate(theta):
                    selected.append(
                        dict(
                            asset=c["asset"],
                            seed=seed,
                            method=method,
                            rank=rank,
                            **{f"u{i}": v for i, v in enumerate(unit)},
                        )
                    )
                    if c["peak_ms"] is None or c["rheobase"] not in x or not 0 <= c["peak_ms"] < 500:
                        continue
                    rng = np.random.default_rng(
                        [int(c["asset"].replace("-", "")[:15], 16), seed, rank, 731]
                    )
                    peak = peak_delay(unit, c["rheobase"] / x.max(), int(rng.integers(2**32)))
                    timing.append(
                        dict(
                            **info,
                            method=method,
                            rank=rank,
                            observed_ms=c["peak_ms"],
                            predicted_ms=peak,
                            amp=c["rheobase"],
                            role="anchor" if c["rheobase"] in x[c["cal"]] else "held",
                        )
                    )
    frames = [pd.DataFrame(rows) for rows in (predictions, timing, selected)]
    for df, name in zip(frames, ("forecasts.csv.gz", "latencies.csv.gz", "parameters.csv.gz")):
        df.to_csv(dest / name, index=False, compression={"method": "gzip", "mtime": 0})
    return frames[:2]


def summarize(forecasts, latencies):
    held = forecasts[forecasts.role != "anchor"].copy()
    held[list(METHODS)] = held[list(METHODS)].subtract(held.target, axis=0).abs()
    rec = held.groupby(["group", "asset"])[list(METHODS)].mean()
    groups = rec.groupby(level="group")
    group_size = groups.size().to_numpy()
    rng = np.random.default_rng(43471)
    n = len(group_size)
    weights = rng.multinomial(n, np.ones(n) / n, size=10000)
    by_group = groups.sum()
    total = weights @ group_size
    paired = {}
    for first, second in [
        ("donor-guided", m) for m in ("counts-only", "donor", "linear", "ABC-guided")
    ] + [("ABC-guided", "ABC-counts")]:
        diff = rec[first] - rec[second]
        draws = weights @ (by_group[first] - by_group[second]).to_numpy() / total
        paired[f"{first} minus {second}"] = {
            "mean": float(diff.mean()),
            "leave_one_subject_out": [float(diff.drop(g, level="group").mean()) for g in by_group.index],
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "wins": int((diff < -1e-9).sum()),
            "ties": int((abs(diff) <= 1e-9).sum()),
            "losses": int((diff > 1e-9).sum()),
        }
    latency = {}
    for name, g in latencies.groupby("method"):
        response = g.groupby("asset").predicted_ms.median()
        truth = g.groupby("asset").observed_ms.first()
        delta = (response - truth).dropna()
        by_location = {}
        for role, frame in g.groupby("role"):
            t = frame.groupby("asset")
            err = (t.predicted_ms.median() - t.observed_ms.first()).dropna()
            by_location[role] = {
                "records": t.ngroups,
                "responders": len(err),
                "mae_ms": float(err.abs().mean()) if len(err) else None,
            }
        latency[name] = {
            "records": len(truth),
            "candidates": len(g),
            "responses": int(g.predicted_ms.notna().sum()),
            "responding_records": len(delta),
            "observed_median_ms": float(truth.median()),
            "predicted_median_ms": float(response.median()),
            "paired_median_bias_ms": float(delta.median()),
            "mae_ms": float(delta.abs().mean()),
            "locations": by_location,
        }
    return {
        "records": len(rec),
        "groups": n,
        "held": len(held.drop_duplicates(["asset", "amp"])),
        "mae": rec.mean().to_dict(),
        "equal_group_mae": groups.mean().mean().to_dict(),
        "contrasts": paired,
        "by_seed": held.groupby(["seed", "asset"])[list(METHODS)]
        .mean()
        .groupby("seed")
        .mean()
        .to_dict("index"),
        "by_location": held.groupby(["role", "asset"])[list(METHODS)]
        .mean()
        .groupby("role")
        .mean()
        .to_dict("index"),
        "latency": latency,
    }


def figure(pred, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = pred[abs(pred.duration - 1) <= 0.01]
    held = primary[primary.role != "anchor"]
    err = held[list(METHODS)].subtract(held.target, axis=0).abs().groupby(held.asset).mean()
    diff = (err["donor-guided"] - err["counts-only"]).sort_values()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.45), layout="constrained")
    left.barh(
        np.arange(len(diff)),
        diff,
        color=["#216574" if d < 0 else "#a75e35" for d in diff],
    )
    left.axvline(0, color="0.25", lw=0.75)
    left.set(
        yticks=[],
        ylabel="One row per recording",
        xlabel="Guided minus anchor-only MAE (spikes)",
        title="A   Effect of guidance",
    )
    example = (
        primary[primary.asset == min(primary.asset)]
        .groupby(["amp", "role"])
        .mean(numeric_only=True)
        .reset_index()
    )
    for key, name, color in [
        ("donor-guided", "Guided diffusion", "#216574"),
        ("counts-only", "Anchor-only diffusion", "#a75e35"),
        ("linear", "Linear", "#555555"),
    ]:
        right.plot(example.amp, example[key], color=color, lw=1.4, label=name)
    for filled in (True, False):
        sub = example[(example.role == "anchor") == filled]
        right.scatter(
            sub.amp,
            sub.target,
            edgecolors="black",
            facecolors="black" if filled else "white",
            s=28,
            zorder=5,
            label="Observed anchor" if filled else "Held observation",
        )
    right.set(
        title="B   One preselected recording",
        xlabel="Injected current (pA)",
        ylabel="Spike count",
    )
    right.legend(fontsize=7, frameon=False)
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    pred, latency = collect(root, dest)
    summary = {}
    for name, f, t in [
        (
            "one_second",
            pred[abs(pred.duration - 1) <= 0.01],
            latency[abs(latency.duration - 1) <= 0.01],
        ),
        ("duration_shift", pred, latency),
    ]:
        summary[name] = summarize(f, t)
    # Post-protocol sensitivity check using labels from the data collectors.
    q = pred.original_qc & (abs(pred.duration - 1) <= 0.01)
    qt = latency.original_qc & (abs(latency.duration - 1) <= 0.01)
    summary["one_second_original_QC_pass"] = summarize(pred[q], latency[qt])
    write_json(dest / "results.json", summary)
    figure(pred, dest / "transfer.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--output", type=Path, default=DEST)
    args = cli.parse_args()
    run(args.run, args.output)
