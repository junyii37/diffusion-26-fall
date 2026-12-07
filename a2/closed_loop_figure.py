"""Compare online replanning with an optimized fixed schedule, alongside measured decision time."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .closed_loop_fit import DOC


def figure(folder):
    results = json.loads((folder / "horizon.json").read_text())
    latency = json.loads((folder / "latency.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained")
    keys = ("independent", "allen-original", "allen-complete", "human-exploratory")
    names = ("Fresh simulation (1,024)", "Allen I (53)", "Allen II (24)", "Human (14 recordings)")
    for i, k in enumerate(keys):
        est, lo, hi = results[k]["one-step/rolling"]["minus_static"]
        left.plot([lo, hi], [i, i], color="#226280", lw=1.8)
        left.scatter(est, i, color="#226280", zorder=3, s=34)
    left.axvline(0, color="#808080", linestyle="--", lw=1)
    left.set(
        yticks=range(4),
        yticklabels=names,
        title="Three-stimulus prediction",
        xlabel="Adaptive minus optimized fixed MAE (spikes)",
    )
    left.invert_yaxis()
    tags = (
        "one-step/fixed",
        "bank/risk",
        "one-step/eig-fast",
        "one-step/risk",
        "one-step/horizon",
        "flow/risk",
    )
    names = (
        "Fixed protocol",
        "Bank / count error",
        "One-step / fast EIG",
        "One-step / count error",
        "One-step / horizon",
        "Flow / count error",
    )
    for i, k in enumerate(tags):
        t = latency[k]
        right.plot([t["median_ms"], t["p95_ms"]], [i, i], color="#747d82")
        right.scatter(t["median_ms"], i, color="#226280", s=26, zorder=3)
        right.scatter(t["p95_ms"], i, color="#747d82", s=18, marker="|")
    right.axvline(1, color="#a24d35", linestyle="--", lw=1)
    right.set(
        xscale="log",
        yticks=range(len(tags)),
        yticklabels=names,
        title="Buffered voltage to next current",
        xticks=[0.1, 0.3, 1, 3, 10],
        xticklabels=["0.1", "0.3", "1", "3", "10"],
        xlabel="Median to 95th percentile (ms)",
    )
    right.invert_yaxis()
    for a in (left, right):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "feasibility.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--doc", type=Path, default=DOC)
    figure(cli.parse_args().doc)
