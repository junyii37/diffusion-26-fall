"""Reveal the cross-waveform outcomes and score the archived predictions by cell."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from .closed_loop_report import paired
from .cross_wave_data import BOUNDS, DOC, SHORT, spikes, voltage


def event(job):
    r, ljp = job
    v = voltage(r, ljp)
    on, off = BOUNDS[r["family"]]
    dt = r["dt"] * 1000
    return spikes(v, round(on / dt), round((off + 4) / dt))


def cell_scores(y, p):
    loss = (p - y) ** 2
    return {
        "brier": float(loss.mean()),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "mean_probability": float(p.mean()),
        "rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
    }


def reliability(probs, truth):
    p = np.concatenate(probs)
    y = np.concatenate(truth)
    w = np.concatenate([np.full(len(a), 1 / len(a)) for a in probs])
    binid = np.minimum((10 * p).astype(int), 9)
    return [
        {
            "bin": int(j),
            "n": int((binid == j).sum()),
            "mean_p": float(np.average(p[binid == j], weights=w[binid == j])),
            "rate": float(np.average(y[binid == j], weights=w[binid == j])),
        }
        for j in np.unique(binid)
    ]


def score():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    fpath = DOC / "forecasts.npz"
    predictions = np.load(fpath)
    names = sorted({k.split("/")[0] for k in predictions.files})
    jobs = [(r, c["ljp"]) for c in cells for r in c["targets"]]
    with ThreadPoolExecutor(15) as pool:
        counts = list(pool.map(event, jobs))
    start = 0
    obs = {}
    for c in cells:
        n = len(c["targets"])
        obs[c["cell"]] = np.array(counts[start : start + n])
        start += n
    np.savez_compressed(DOC / "outcomes.npz", **obs)
    report = {}
    for family in SHORT:
        cases = []
        truth = []
        dates = []
        ids = []
        for c in cells:
            mask = np.array([r["family"] == family for r in c["targets"]])
            if not mask.any():
                continue
            nid = c["cell"]
            cases.append(mask)
            truth.append((obs[nid][mask] > 0).astype(float))
            dates.append(c["date"])
            ids.append(nid)
        records = {}
        details = {}
        for name in names:
            probs = [
                predictions[name + "/" + i][m] for i, m in zip(ids, cases, strict=True)
            ]
            if not all(
                np.isfinite(a).all() and np.all((a >= 0) & (a <= 1)) for a in probs
            ):
                raise ValueError(name)
            rows = [cell_scores(y, p) for y, p in zip(truth, probs, strict=True)]
            details[name] = rows
            auc = [r["auc"] for r in rows if r["auc"] is not None]
            records[name] = {
                m: float(np.mean([r[m] for r in rows]))
                for m in ("brier", "accuracy", "rate", "mean_probability")
            }
            records[name].update(
                {
                    "within_cell_auc": float(np.mean(auc)) if auc else None,
                    "reliability": reliability(probs, truth),
                }
            )
        for name in names:
            delta = np.array(
                [
                    a["brier"] - b["brier"]
                    for a, b in zip(details["diffusion"], details[name], strict=True)
                ]
            )
            records[name]["diff_minus_cell"] = paired(delta)
            records[name]["diff_minus_date"] = paired(delta, dates)
        report[family] = {
            "cells": len(ids),
            "dates": len(set(dates)),
            "queries": sum(map(len, truth)),
            "positive": int(sum(y.sum() for y in truth)),
            "mixed_cells": sum(len(np.unique(y)) == 2 for y in truth),
            "cell_ids": ids,
            "per_cell": details,
            "methods": records,
        }
        print(
            family,
            report[family]["cells"],
            report[family]["queries"],
            report[family]["positive"],
            [(k, round(v["brier"], 4)) for k, v in records.items()],
            flush=True,
        )
    (DOC / "scores.json").write_text(
        json.dumps(
            {
                "forecast_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "families": report,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    score()
