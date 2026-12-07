"""Summarize archived per-cell event counts and single-cell timing observations."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm

from .sampling_supplement import AMPS, BUDGETS, CURRENT_GRID, DOC, DURATION_GRID, METHODS, WIDTHS

NAMES = {
    "diffusion": "一步扩散",
    "scratch": "从头训练",
    "point-residual": "经验残差",
    "mdn": "混合密度网络",
    "flow": "条件流",
    "point": "单组参数",
}
COLORS = ("#00726e", "#d0771e", "#7a579b", "#2868ac", "#b63f55")
MARKERS = ("o", "s", "^", "D", "x")
COHORTS = ("test", "repeat")


def write_csv(filename, rows):
    with (DOC / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_weights(n):
    """Paired bootstrap of cells within each equal-sized cohort."""
    rng = np.random.default_rng(36419)
    return np.concatenate(
        [rng.multinomial(n, np.full(n, 1 / n), size=2000) for _ in COHORTS], axis=1
    ) / (2 * n)


def interval(weights, values):
    return np.quantile(weights @ values, [0.025, 0.975], axis=0)


def costs(data, timing):
    y = np.concatenate([d["truth"] for d in data])
    weights = bootstrap_weights(len(y) // 2)
    rows = []
    for name in METHODS:
        counts = np.concatenate([d["counts/" + name] for d in data])
        for k in (1,) if name == "point" else BUDGETS:
            blocks = counts.reshape(len(y), -1, max(1, k // 8), 3).sum(2)
            loss = ((blocks / k - y[:, None, :]) ** 2).mean(1)
            mean = loss.mean(0)
            first, second = np.split(loss[:, 1], 2)
            lo, hi = interval(weights, loss[:, 1])
            read, total = timing[f"{name}/{k}"].T
            rows.append(
                {
                    "method": name,
                    "samples": k,
                    "brier_2": mean[0],
                    "brier_5": mean[1],
                    "brier_10": mean[2],
                    "brier_avg": mean.mean(),
                    "low_5": lo,
                    "high_5": hi,
                    "first_5": first.mean(),
                    "second_5": second.mean(),
                    "read_ms": np.median(read),
                    "read_p95": np.quantile(read, 0.95),
                    "total_ms": np.median(total),
                    "total_p95": np.quantile(total, 0.95),
                }
            )
    write_csv("budgets.csv", rows)
    selected = []
    for name in METHODS:
        eligible = [r for r in rows if r["method"] == name and r["first_5"] <= 0.070]
        if eligible:
            row = min(eligible, key=lambda r: r["total_ms"])
            selected.append(
                {
                    "method": name,
                    "samples": row["samples"],
                    "total_ms": row["total_ms"],
                    "first_5": row["first_5"],
                    "second_5": row["second_5"],
                    "passes_second": row["second_5"] <= 0.070,
                }
            )
        else:
            selected.append(
                {
                    "method": name,
                    "samples": None,
                    "total_ms": None,
                    "first_5": None,
                    "second_5": None,
                    "passes_second": False,
                }
            )
        both = [r for r in eligible if r["second_5"] <= 0.070]
        fastest = min(both, key=lambda r: r["total_ms"], default=None)
        selected[-1]["descriptive_both_samples"] = fastest["samples"] if fastest else None
        selected[-1]["descriptive_both_ms"] = fastest["total_ms"] if fastest else None
    write_csv("target.csv", selected)
    return rows


def grid(data):
    truth = np.concatenate([d["grid_truth"] for d in data])
    weights = bootstrap_weights(len(truth) // 2)
    rate = truth.mean(0)
    masks = {"low": rate < 0.2, "transition": (0.2 <= rate) & (rate <= 0.8), "high": rate > 0.8}
    point = np.concatenate([d["grid/point"] for d in data])
    point_loss = (point.astype(float) - truth) ** 2
    rows, regions, maps = [], [], {}
    for name in METHODS:
        n = 1 if name == "point" else 64
        forecast = np.concatenate([d["grid/" + name] for d in data]) / n
        loss = (forecast - truth) ** 2
        diff = loss - point_loss
        maps[name] = loss.mean(0)
        low, high = interval(weights, diff)
        for j, (width, amp) in enumerate(zip(DURATION_GRID, CURRENT_GRID, strict=True)):
            rows.append(
                {
                    "method": name,
                    "duration_ms": width,
                    "current_pA": amp,
                    "rate": rate[j],
                    "brier": maps[name][j],
                    "delta_vs_point": diff[:, j].mean(),
                    "low_delta": low[j],
                    "high_delta": high[j],
                    "first_brier": loss[: len(truth) // 2, j].mean(),
                    "second_brier": loss[len(truth) // 2 :, j].mean(),
                }
            )
        for region, ix in masks.items():
            if not ix.any():
                continue
            delta = diff[:, ix].mean(1)
            lo, hi = interval(weights, delta)
            regions.append(
                {
                    "method": name,
                    "region": region,
                    "queries": int(ix.sum()),
                    "brier": loss[:, ix].mean(),
                    "delta_vs_point": delta.mean(),
                    "low_delta": lo,
                    "high_delta": hi,
                }
            )
    write_csv("grid.csv", rows)
    write_csv("regions.csv", regions)
    return rate, maps


def plot_costs(rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for name, col, marker in zip(METHODS[:-1], COLORS, MARKERS, strict=True):
        values = [r for r in rows if r["method"] == name]
        ks = [r["samples"] for r in values]
        for ax, x, key in zip(
            axes.flat,
            (ks, ks, ks, [r["total_ms"] for r in values]),
            ("brier_5", "read_ms", "total_ms", "brier_5"),
            strict=True,
        ):
            ax.plot(
                x,
                [r[key] for r in values],
                color=col,
                marker=marker,
                ms=4,
                lw=1.45,
                label=NAMES[name],
            )
    for ax, title, ylabel in zip(
        axes.flat,
        ("预测误差", "编码与参数读出", "三种刺激的完整预测", "误差与完整耗时"),
        ("5 ms 脉冲 Brier", "耗时中位数（ms）", "耗时中位数（ms）", "5 ms 脉冲 Brier"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[:3]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, labels=[str(n) for n in BUDGETS])
        ax.set_xlabel("每个细胞的参数样本数")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_yticks([0.3, 0.5, 1, 2, 3], labels=["0.3", "0.5", "1", "2", "3"])
    axes[0, 1].minorticks_off()
    axes[1, 1].set_xlabel("三种刺激的完整耗时（ms）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.1)
    fig.savefig(DOC / "budget-curves.png", dpi=190)
    plt.close(fig)


def plot_grid(rate, maps):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.3), layout="constrained")
    maximum = max(v.max() for v in maps.values())
    for ax, name in zip(axes.flat, METHODS, strict=True):
        im = ax.imshow(
            maps[name].reshape(len(WIDTHS), -1),
            origin="lower",
            aspect="auto",
            cmap="YlGnBu",
            vmin=0,
            vmax=maximum,
        )
        ax.set_title(NAMES[name], fontsize=11)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75)
    cbar.set_label("Brier 分数")
    format_grid(axes)
    fig.savefig(DOC / "grid-errors.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    delta = maps["diffusion"] - maps["point"]
    extrema = max(abs(delta))
    panels = [
        (rate, "真参数仿真的放电比例", "viridis", None),
        (
            delta,
            "一步扩散相对单组参数的 Brier 差",
            "RdBu_r",
            TwoSlopeNorm(vmin=-extrema, vcenter=0, vmax=extrema),
        ),
    ]
    for ax, (v, title, cmap, norm) in zip(axes, panels, strict=True):
        im = ax.imshow(
            v.reshape(len(WIDTHS), -1), origin="lower", aspect="auto", cmap=cmap, norm=norm
        )
        fig.colorbar(im, ax=ax, shrink=0.83)
        ax.set_title(title, fontsize=11)
        for iy, ix in zip(*np.where(((rate >= 0.2) & (rate <= 0.8)).reshape(len(WIDTHS), -1))):
            ax.plot(ix, iy, marker="o", ms=4, markerfacecolor="none", markeredgecolor="white")
    format_grid(axes)
    fig.savefig(DOC / "grid-transition.png", dpi=190)
    plt.close(fig)


def format_grid(axes):
    for ax in axes.flat:
        ax.set_xticks(range(len(AMPS)), labels=[str(int(a)) for a in AMPS], rotation=40)
        ax.set_yticks(range(len(WIDTHS)), labels=[str(int(d)) for d in WIDTHS])
        ax.set_xlabel("电流幅度（pA）")
        ax.set_ylabel("时长（ms）")


if __name__ == "__main__":
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=font).get_name(),
            "font.size": 9,
            "axes.unicode_minus": False,
        }
    )
    with (
        np.load(DOC / "test.npz") as test,
        np.load(DOC / "repeat.npz") as repeat,
        np.load(DOC / "timing.npz") as times,
    ):
        rows = costs((test, repeat), times)
        rate, maps = grid((test, repeat))
    plot_costs(rows)
    plot_grid(rate, maps)
