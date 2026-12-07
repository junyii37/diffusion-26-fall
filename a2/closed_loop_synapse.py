"""Can a second current distinguish synchronous conductance inputs in unseen HH cells?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import hh
from .joint_input_data import DT, N0, PRE, WIDTH, events, features, physical

BIASES = np.array([3.0, -3.0, 0.0, 6.0, 9.0])
ROOT = Path("runs/closed-loop")
DOC = Path("docs/closed-loop")


@njit(cache=True)
def voltage_with_current(cell, ge, gi, current, noise, g_m=0.07):
    # Exponential membrane update with total conductance held fixed over each integration step.
    v = -70.0
    m, h, n, p = hh._rates(v, -60.0, 600.0)[:4]
    out = np.empty(len(ge) + 1)
    out[0] = v
    for i in range(len(ge)):
        sodium = cell[0] * m**3 * h
        pot = cell[1] * n**4 + g_m * p
        total = sodium + pot + cell[2] + ge[i] + gi[i]
        # Reversal potentials (mV) are 0 for excitation and -80 for inhibition.
        steady = (
            53 * sodium
            - 107 * pot
            - 70 * cell[2]
            - 80 * gi[i]
            + current[i]
            + 0.1 * noise[i] / np.sqrt(DT)
        ) / total
        v = steady + (v - steady) * np.exp(-DT * total)
        out[i + 1] = v
        m0, h0, n0, p0, rm, rh, rn, rp = hh._rates(v, -60.0, 600.0)
        m = m0 + (m - m0) * np.exp(-DT * rm)
        h = h0 + (h - h0) * np.exp(-DT * rh)
        n = n0 + (n - n0) * np.exp(-DT * rn)
        p = p0 + (p - p0) * np.exp(-DT * rp)
    return out


@njit(cache=True)
def voltage(cell, ge, gi, bias, noise):
    current = np.full(len(ge), float(bias))
    current[:N0] = 0.0
    return voltage_with_current(cell, ge, gi, current, noise)


def trace_features(v):
    f = features(v)[0]
    # Velocity through -20 mV on the rising and falling branch of each action potential.
    slope = np.diff(v) / 0.25
    pairs = ((v[:-1] < -20) & (v[1:] >= -20), (v[:-1] >= -20) & (v[1:] < -20))
    return np.r_[f, [np.median(slope[k]) if k.any() else 0.0 for k in pairs]]


def traces(job):
    unit, seed = job
    theta = physical(unit)
    rng = np.random.default_rng(seed)
    decay = np.exp(-DT / 5)
    results = []
    delta = []
    for bias in BIASES:
        ep = events(theta[[3, 5]], rng)
        ip = events(theta[[4, 6]], rng)
        shared = events([200, 200], rng)
        noise = rng.standard_normal(N0 + len(ep))
        sensor = 0.25 * rng.standard_normal(PRE + 2 * WIDTH + 1)
        base = []
        for h in (0, 1):
            # At -65 mV both jumps have magnitude 1.5 microampere per square cm.
            ge = np.r_[np.zeros(N0), lfilter([1.5 / 65], [1, -decay], ep + h * shared)]
            gi = np.r_[np.zeros(N0), lfilter([1.5 / 15], [1, -decay], ip + h * shared)]
            base.append(voltage(theta[:3], ge, gi, bias, noise)[::5] + sensor)
        results.append([trace_features(v) for v in base])
        delta.append(np.max(abs(base[0] - base[1])))
    return np.array(results), np.array(delta)


def simulate(root):
    rng = np.random.default_rng(717610)
    u = rng.random((2048, 7))
    u[:, 3:] *= 0.75
    seeds = rng.integers(2**32, size=len(u))
    with ProcessPoolExecutor(2) as pool:
        f, d = zip(*pool.map(traces, zip(u, seeds, strict=True), chunksize=8), strict=True)
    np.savez_compressed(
        root / "conductance.npz", features=np.stack(f), delta_mV=np.stack(d), unit=u, seeds=seeds
    )


def individual_loss(prob, labels):
    return -np.log(np.where(labels == 1, prob, 1 - prob).clip(1e-8, 1.0))


def assess(root, doc):
    with np.load(root / "conductance.npz") as z:
        fs = z["features"]
        delta = z["delta_mV"][1536:]
    n, nb, _, dim = fs.shape
    y = np.tile([0, 1], n)
    # Both truths of each simulated cell always stay in a single split.
    tr, va, te = np.split(np.arange(2 * n), [2048, 3072])
    first = fs[:, 0].reshape(-1, dim)
    proba = []
    risks = []
    for j in range(nb):
        x = first if j == 0 else np.c_[first, fs[:, j].reshape(-1, dim)]
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=12,
            l2_regularization=3,
            random_state=628,
            early_stopping=False,
        )
        clf.fit(x[tr], y[tr])
        proba.append(clf.predict_proba(x[te])[:, 1])
        if j:
            val_loss = individual_loss(clf.predict_proba(x[va])[:, 1], y[va])
            # Learn expected loss of this second action using first-trace features alone.
            reg = HistGradientBoostingRegressor(
                max_iter=45,
                max_leaf_nodes=5,
                min_samples_leaf=60,
                l2_regularization=6,
                random_state=628,
                early_stopping=False,
            )
            reg.fit(first[va], val_loss)
            risks.append((val_loss.mean(), reg.predict(first[te])))
    prob = np.array(proba)
    static = int(np.argmin([r[0] for r in risks])) + 1
    chosen = np.argmin([r[1] for r in risks], axis=0) + 1
    inds = np.arange(len(te))
    preds = {f"fixed_{BIASES[j]:g}": prob[j] for j in range(1, nb)}
    preds.update(first=prob[0], best_static=prob[static], adaptive=prob[chosen, inds])
    losses = {k: individual_loss(p, y[te]).reshape(-1, 2).mean(1) for k, p in preds.items()}
    from .closed_loop_report import paired

    summary = {
        "n_train_cells": 1024,
        "n_validation_cells": 512,
        "n_test_cells": 512,
        "best_static_uA_cm2": BIASES[static],
        "choices": {str(b): int((BIASES[chosen] == b).sum()) for b in BIASES[1:]},
        "max_voltage_shift_mV_first": np.quantile(delta[:, 0], [0, 0.5, 1]).tolist(),
        "cell_pairs_with_nonidentical_first_voltage": int((delta[:, 0] > 0).sum()),
        "scores": {
            k: {
                "accuracy": float(((p >= 0.5) == y[te]).mean()),
                "log_loss": float(losses[k].mean()),
                "brier": float(np.mean((p - y[te]) ** 2)),
            }
            for k, p in preds.items()
        },
        "adaptive_minus_static_logloss": paired(losses["adaptive"] - losses["best_static"]),
        "adaptive_minus_first_logloss": paired(losses["adaptive"] - losses["first"]),
    }
    doc.mkdir(exist_ok=True, parents=True)
    (doc / "conductance.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        doc / "conductance-scores.npz",
        probs=prob,
        labels=y[te],
        chosen_bias=BIASES[chosen],
        biases=BIASES,
        delta_mV=delta,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("simulate", "assess"))
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--doc", type=Path, default=DOC)
    a = cli.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    if a.mode == "simulate":
        simulate(a.run)
    else:
        assess(a.run, a.doc)
