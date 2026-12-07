"""Count every classification at a target accuracy, and score all methods at common wall-clock budgets."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import beta

from .active_data import ART, DOC, RUN, parameters, prefix_features, read
from .active_design import get_net, score_actions
from .closed_loop_report import paired
from .closed_loop_synapse import trace_features
from .joint_input_data import physical
from .sequential_posterior import Observers
from .sequential_stop import MODELS, POLICIES, policy_x
from .waveform_data import CURRENTS, measure_voltage

GOAL = 0.90
GRID = np.linspace(0.5, 1.0, 51)
BUDGET_MS = np.array([550, 1100, 1650, 2200, 2750])
WINDOW_MS = 530.0


def lower(correct, n):
    return float(beta.ppf(0.05, correct, n - correct + 1)) if correct else 0.0


def forced(p, cut):
    confident = np.maximum(p, 1 - p) >= cut
    confident[:, -1] = True
    t = confident.argmax(1)
    return t, (p[np.arange(len(p)), t] >= 0.5)


def freeze(run, art):
    rows = {}
    with np.load(run / "calibration-paths.npz") as z:
        label = z["label"]
        for policy in POLICIES:
            for model in MODELS:
                key = f"{policy}/{model}"
                p = z["class/" + key][:, :, 0]
                options = []
                for cutoff in GRID:
                    t, guess = forced(p, cutoff)
                    ncorrect = int((guess == label).sum())
                    options.append(
                        {
                            "threshold": cutoff,
                            "accuracy": ncorrect / len(label),
                            "lcb": lower(ncorrect, len(label)),
                            "shots": float(1 + t.mean()),
                        }
                    )
                eligible = [o for o in options if o["lcb"] >= GOAL]
                pick = (
                    min(eligible, key=lambda o: (o["shots"], -o["accuracy"]))
                    if eligible
                    else max(options, key=lambda o: (o["accuracy"], -o["shots"]))
                )
                rows[key] = {**pick, "calibrated": bool(eligible)}
    (art / "accuracy-workpoints.json").write_text(json.dumps(rows, indent=2) + "\n")


def raw_waveforms(d, i):
    u = d["unit"][i]
    g = parameters(u[:5])
    theta = physical(np.r_[u[:3], u[5:]])
    rng = np.random.default_rng(d["seeds"][i])
    return [
        measure_voltage(theta, d["label"][i], cur * 12000 / g[4], rng, g[3]) for cur in CURRENTS
    ]


def profile(run, art, doc, n=96):
    """Benchmark batch one online; the reference recording clock advances 530 ms per query."""
    obs = Observers(art)
    policy = get_net(
        torch.load(art / "sequential-policy.pt", weights_only=True)["policies"]["class"]
    )
    d = read(run, "stopping-cal")
    indices = np.random.default_rng(887423).choice(len(d["label"]), n + 8, replace=False)
    rng = np.random.default_rng(37513)
    saved = {}
    with np.load(run / "calibration-paths.npz") as z:
        paths = {k: z[f"class/{k}/paths"] for k in POLICIES}
    for j, i in enumerate(indices):
        raw = raw_waveforms(d, i)
        for route in POLICIES:
            steps = paths[route][i]
            for model in MODELS:
                f = np.zeros((1, 9, obs.library.shape[2]), np.float32)
                mask = np.zeros((1, 9), bool)
                times = []
                for depth, a in enumerate(steps):
                    mask[0, a] = True
                    if model == "bank":
                        # The reference library and geometry indices may be prepared before a session.
                        obs.knn(f, mask)
                    begin = perf_counter_ns()
                    waveform = raw[a]
                    ff = np.r_[
                        trace_features(waveform),
                        *[prefix_features(waveform, t) for t in (0.5, 10, 100)],
                    ].astype(np.float32)
                    pc = obs.pca
                    row = ((ff - pc["center"][a]) / pc["scale"][a]).clip(-8, 8)
                    f[0, a] = np.r_[row @ pc["axes"], row[[2, 14, 15, 22, 34, 35, 42, 43]]]
                    noise = (
                        rng.standard_normal((1, 128, 6)).astype(np.float32)
                        if model == "diffusion"
                        else np.empty((1, 128, 6), np.float32)
                    )
                    p = obs.estimates(model, f, mask, noise, 3251 + j * 17 + depth)
                    _ = max(float(p[0, 0]), 1 - float(p[0, 0]))
                    mid = perf_counter_ns()
                    if route == "adaptive" and depth < 4:
                        if model == "diffusion":
                            belief = p
                        else:
                            eps = rng.standard_normal((1, 128, 6)).astype(np.float32)
                            belief = obs.estimates("diffusion", f, mask, eps, 0)
                        ranks = score_actions(policy, policy_x(f, mask, belief))
                        int(np.where(mask[:, 1:], np.inf, ranks).argmin(1)[0])
                    elif depth < 4:
                        int(steps[depth + 1])
                    end = perf_counter_ns()
                    times.append(((mid - begin) / 1e6, (end - mid) / 1e6))
                if j >= 8:
                    saved.setdefault(route + "/" + model, []).append(times)
    np.savez_compressed(doc / "budget-runtime.npz", **saved)


def time_table(profile, n, seed):
    # Resample entire measured compute trajectories, retaining correlation between probes.
    idx = np.random.default_rng(seed).integers(len(profile), size=n)
    proc, action = profile[idx].transpose(2, 0, 1)
    wait = np.column_stack((np.zeros(n), np.cumsum(action[:, :-1], axis=1)))
    return np.cumsum(WINDOW_MS + proc, axis=1) + wait


def score(split, art, doc):
    work = json.loads((art / "accuracy-workpoints.json").read_text())
    metrics, raw = {}, {}
    with np.load(doc / f"stopping-{split}.npz") as z, np.load(doc / "budget-runtime.npz") as timer:
        label = z["label"]
        for key, op in work.items():
            p = z["class/" + key][:, :, 0]
            t, guess = forced(p, op["threshold"])
            correct = guess == label
            ms = time_table(timer[key], len(p), 19559)
            used_ms = ms[np.arange(len(p)), t]
            lcb = lower(int(correct.sum()), len(p))
            n = len(p)
            budget = []
            for b in BUDGET_MS:
                last = (ms <= b).sum(1) - 1
                # The balanced training prior gives zero as the deterministic tie break at time zero.
                scored = (
                    np.where(last >= 0, p[np.arange(n), np.maximum(last, 0)] >= 0.5, False) == label
                )
                budget.append(
                    {
                        "ms": int(b),
                        "accuracy": float(scored.mean()),
                        "lcb": lower(int(scored.sum()), n),
                        "mean_completed": float((last + 1).mean()),
                    }
                )
                raw[key + "/correct-" + str(b)] = scored
            metrics[key] = {
                "calibration": op,
                "n": n,
                "accuracy": float(correct.mean()),
                "lower95": lcb,
                "mean_shots": float((t + 1).mean()),
                "mean_total_ms": float(used_ms.mean()),
                "certified": op["calibrated"] and lcb >= GOAL,
                "reached_cap": float((t == 4).mean()),
                "budgets": budget,
                "fixed_pulses_accuracy": ((p >= 0.5) == label[:, None]).mean(0).tolist(),
                "single_cpu_ms_p50_p95": np.quantile(timer[key].sum(2), [0.5, 0.95]).tolist(),
            }
            raw.update({key + "/correct": correct, key + "/shots": t + 1, key + "/ms": used_ms})
    eligible = [k for k, v in metrics.items() if v["certified"]]
    best = min(eligible, key=lambda k: metrics[k]["mean_total_ms"]) if eligible else None
    best_shots = min(eligible, key=lambda k: metrics[k]["mean_shots"]) if eligible else None
    diffs = {}
    if best:
        for k in eligible:
            diffs[k] = {
                field: paired(raw[best + "/" + field] - raw[k + "/" + field])
                for field in ("shots", "ms")
            }
    report = {
        "n": len(label),
        "methods": metrics,
        "fastest_certified": best,
        "fewest_certified": best_shots,
        "paired_fastest_minus": diffs,
    }
    (doc / f"budget-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(doc / f"budget-{split}.npz", **raw)
    print("budget", split, best, best_shots, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "time", "score"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.mode == "freeze":
        freeze(a.run, a.art)
    elif a.mode == "time":
        profile(a.run, a.art, a.doc)
    else:
        for s in ("test", "repeat"):
            score(s, a.art, a.doc)
