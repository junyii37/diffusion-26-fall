"""Recompute the two headline comparisons from per-cell frozen outcomes and draw report figures."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .accuracy_budget import lower
from .active_data import DOC
from .closed_loop_report import paired


def aggregate():
    splits = ("test", "repeat")
    tables = [json.loads((DOC / f"spectral-{s}.json").read_text())["methods"] for s in splits]
    out = {}
    rows = {}
    for s in splits:
        with np.load(DOC / f"spectral-{s}.npz") as z:
            for k in tables[0]:
                cap, route, model = k.split("/")
                c = z[k + "/correct"]
                truth = z["label"]
                prob = z[route + "/" + model]
                last = z[k + "/shots"].astype(int) - 1
                np.testing.assert_array_equal((prob[np.arange(len(c)), last] >= 0.5) == truth, c)
                assert np.all((last >= 0) & (last < int(cap)))
                for m in ("correct", "ms", "shots"):
                    rows.setdefault(k + "/" + m, []).append(z[k + "/" + m])
                for i in range(1, int(cap) + 1):
                    rows.setdefault(k + f"/deadline-{i}", []).append(z[f"correct/{k}/{i * 550}"])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    for k in tables[0]:
        t = rows[k + "/shots"]
        good = rows[k + "/correct"]
        out[k] = {
            "n": len(t),
            "correct": int(good.sum()),
            "accuracy": float(good.mean()),
            "lower95": lower(int(good.sum()), len(t)),
            "shots": float(t.mean()),
            "ms": float(rows[k + "/ms"].mean()),
            "two_confirmations": all(v[k]["certified"] for v in tables),
            "budgets": [
                float(rows[k + f"/deadline-{i}"].mean()) for i in range(1, int(k.split("/")[0]) + 1)
            ],
        }
    compare = {}
    for cap in (5, 9):

        def diff(k, r, m, cap=cap):
            return paired(
                rows[f"{cap}/{k}/{m}"].astype(float) - rows[f"{cap}/{r}/{m}"].astype(float)
            )

        direct = "fixed/direct"
        diffusion = "fixed/diffusion"
        compare[str(cap)] = {
            "diffusion_minus_direct": {
                m: diff(diffusion, direct, m) for m in ("shots", "ms", "correct")
            },
            "deadline_accuracy_difference": {
                str(i * 550): diff(diffusion, direct, "deadline-" + str(i))
                for i in range(1, cap + 1)
            },
        }
    short = {}
    for method in ("direct", "diffusion"):
        k = "5/fixed/" + method
        short[method] = {
            "saved_vs_three": paired(3 - rows[k + "/shots"]),
            "correctness_vs_three": paired(
                rows[k + "/correct"].astype(float) - rows[k + "/deadline-3"].astype(float)
            ),
        }
    summary = {"methods": out, "paired": compare, "early_vs_three": short}
    (DOC / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (DOC / "operating-points.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            (
                "cohort",
                "max_pulses",
                "policy",
                "readout",
                "n",
                "accuracy",
                "one_sided_95_lower",
                "mean_pulses",
                "mean_total_ms",
                "passes",
                "deadline_ms",
                "deadline_accuracy",
            )
        )
        for cohort, stats in zip(splits, tables, strict=True):
            for k, r in stats.items():
                for i, acc in enumerate(r["budgets"], 1):
                    w.writerow(
                        (
                            cohort,
                            *k.split("/"),
                            r["n"] if "n" in r else len(rows[k + "/shots"]) // 2,
                            r["accuracy"],
                            r["lower95"],
                            r["mean_shots"],
                            r["mean_total_ms"],
                            r["certified"],
                            550 * i,
                            acc,
                        )
                    )
    return out


def figures(results):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#22323b",
            "text.color": "#172e38",
            "font.family": "DejaVu Sans",
        }
    )
    colors = {
        "direct": "#a25524",
        "diffusion": "#176b80",
        "additive": "#70786f",
        "gaussian": "#989da0",
    }
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10.7, 4.05), layout="constrained", gridspec_kw={"width_ratios": [0.94, 1.28]}
    )
    names = ("fixed/direct", "fixed/diffusion", "adaptive/direct", "adaptive/diffusion")
    labs = ("Fixed · direct", "Fixed · diffusion", "Adaptive · direct", "Adaptive · diffusion")
    for i, (k, label) in enumerate(zip(names, labs, strict=True)):
        r = results["5/" + k]
        a.hlines(i, 0, r["shots"], color="#dfe4e3", lw=4)
        a.plot(r["shots"], i, "o", color=colors[k.split("/")[1]], ms=8)
        a.text(
            r["shots"] + 0.035,
            i,
            f"{r['shots']:.2f}  ({100 * r['accuracy']:.1f}%)",
            va="center",
            fontsize=9,
        )
    a.set(
        yticks=range(4),
        yticklabels=labs,
        xlim=(0, 3.35),
        ylim=(3.6, -0.65),
        xlabel="Mean stimulus count per cell",
    )
    a.set_title("Accuracy-constrained stopping", loc="left", fontweight="bold")
    x = np.arange(1, 10) * 0.55
    for k, label, style in (
        ("fixed/diffusion", "Diffusion, fixed", "-o"),
        ("fixed/direct", "Direct, fixed", "--s"),
        ("random/diffusion", "Diffusion, random", ":^"),
        ("fixed/additive", "Evidence sum, fixed", "-."),
        ("fixed/gaussian", "Gaussian, fixed", ":"),
    ):
        b.plot(
            x,
            100 * np.array(results["9/" + k]["budgets"]),
            style,
            lw=1.7,
            ms=3.4,
            label=label,
            color=(colors[k.split("/")[1]] if "random" not in k else "#7398a3"),
        )
    b.axhline(90, color="#818580", ls="--", lw=0.9)
    b.set(
        xlabel="Time from acquisition onset (s)",
        ylabel="Classification accuracy (%)",
        ylim=(64, 99),
        xticks=[0.55, 1.65, 2.75, 3.85, 4.95],
    )
    b.set_title("Accuracy at fixed time budgets", loc="left", fontweight="bold")
    b.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(DOC / "accuracy-time.png", dpi=190)
    plt.close(fig)

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 3.85), layout="constrained", gridspec_kw={"width_ratios": [1, 1.1]}
    )
    props = [
        json.loads((DOC / f"properties-{s}.json").read_text())["high-positive"]["means"]
        for s in ("test", "repeat")
    ]
    for i, k in enumerate(("timing", "waveform", "phase", "transients", "MDN5")):
        ae = np.mean(
            [np.array(v[k]["ae"])[-2:] / np.array(v["prior"]["ae"])[-2:] for v in props], axis=0
        )
        a.scatter(ae[0], i, color="#176b80", label="Slow potassium" if i == 0 else None)
        a.scatter(ae[1], i, color="#a25524", marker="s", label="Area" if i == 0 else None)
    a.set(
        yticks=range(5),
        yticklabels=["Spike timing", "Waveform", "+ phase slopes", "+ transients", "MDN5 (full)"],
        xlabel="MAE / prior MAE",
        ylim=(4.9, -0.6),
        xlim=(0, 1),
    )
    a.set_title("Known simulated parameters", loc="left", fontweight="bold")
    a.legend(loc="lower right", frameon=False, fontsize=8)
    morph = json.loads((DOC / "morphology.json").read_text())
    for i, (k, r) in enumerate(morph.items()):
        lo, m, hi = np.array(r["cuts"]["480"]["area90"]) / 1000
        b.hlines(i, lo, hi, color="#176b80", lw=2)
        b.scatter(m, i, color="#176b80", label="Electrical estimate (90%)" if i == 0 else None)
        b.scatter(
            r["morphology"]["soma_dendrite"] / 1000,
            i,
            marker="D",
            color="#a25524",
            label="Reconstruction" if i == 0 else None,
        )
    b.set(
        yticks=range(4),
        yticklabels=list(morph),
        xlabel="Surface area (1,000 µm²)",
        ylim=(3.8, -0.6),
    )
    b.set_title("Independent morphology", loc="left", fontweight="bold")
    b.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(DOC / "properties.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    figures(aggregate())
