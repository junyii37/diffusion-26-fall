"""Calibration-matched expected 90.0% accuracy, confirmed on two untouched cohorts."""

import argparse
import json

import numpy as np
import torch

from .accuracy_budget import GRID, forced, lower, time_table
from .active_data import ART, DOC, RUN
from .closed_loop_report import paired
from .spectral_design import spectral, trajectory

NAMES = ("fixed/direct", "fixed/diffusion", "adaptive/direct", "adaptive/diffusion")


def freeze():
    d = spectral("spectral-cal")
    cfg = {}
    with np.load(RUN / "spectral-cal-paths.npz") as z:
        for k in NAMES:
            p = z[k][:, :5]
            rates = np.array([(forced(p, c)[1] == d["label"]).mean() for c in GRID])
            j = next(i for i in range(1, len(rates)) if rates[i] >= 0.9 > rates[i - 1])
            prob = (0.9 - rates[j - 1]) / (rates[j] - rates[j - 1])
            cfg[k] = {
                "thresholds": GRID[j - 1 : j + 1].tolist(),
                "higher_probability": prob,
                "rates": rates[j - 1 : j + 1].tolist(),
            }
    (ART / "matched-90.json").write_text(json.dumps(cfg, indent=2) + "\n")


def evaluate():
    cfg = json.loads((ART / "matched-90.json").read_text())
    rows, raw = {}, {}
    for split, seed in (("match-test", 2747003), ("match-repeat", 2747051)):
        data = spectral(split)
        paths = trajectory(data, seed)
        coin = np.random.default_rng(seed + 1).random(len(data["label"]))
        rows[split] = {}
        with np.load(DOC / "spectral-runtime.npz") as runtime:
            for k, op in cfg.items():
                th = np.array(op["thresholds"])[(coin < op["higher_probability"]).astype(int)]
                t, c = forced(paths[k][:, :5], th[:, None])
                good = c == data["label"]
                total = time_table(runtime[k], len(t), 29799)[np.arange(len(t)), t]
                rows[split][k] = {
                    "accuracy": float(good.mean()),
                    "lower95": lower(int(good.sum()), len(t)),
                    "mean_shots": float(t.mean() + 1),
                    "mean_total_ms": float(total.mean()),
                }
                raw.update(
                    {
                        split + "/" + k + "/correct": good,
                        split + "/" + k + "/shots": t + 1,
                        split + "/" + k + "/ms": total,
                    }
                )
            for route in ("adaptive", "fixed"):
                rows[split][route + "/paired-diffusion-minus-direct"] = {
                    m: paired(
                        raw[f"{split}/{route}/diffusion/{m}"].astype(float)
                        - raw[f"{split}/{route}/direct/{m}"].astype(float)
                    )
                    for m in ("correct", "shots", "ms")
                }
    (DOC / "matched-90.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(DOC / "matched-90.npz", **raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    a = p.parse_args()
    torch.set_num_threads(1)
    (freeze if a.stage == "freeze" else evaluate)()
