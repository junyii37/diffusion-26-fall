"""Budget-matched online stopping with simultaneous split-conformal sets across adaptive looks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import entr

from .active_data import ART, DOC, RUN, read, view
from .active_design import get_net, score_actions
from .active_observer import FULL
from .closed_loop_report import paired
from .conditional_bench import NormalizedMLP, optimize
from .sequential_posterior import (
    MAX_PULSES,
    Observers,
    encode,
    read_context,
    schedule_masks,
)

GOALS = ("class", "area")
POLICIES = ("fixed", "adaptive", "random")
MODELS = ("diffusion", "MDN5", "bank", "direct")
LEVELS = (0.80, 0.90, 0.95)


def policy_x(f, mask, p):
    return np.column_stack(
        (read_context(f, mask), p[:, 0], (p[:, 1] - 16000) / 8000, p[:, 2] / 8000)
    ).astype(np.float32)


def costs(pred, d):
    p, median, scale = pred.T
    label = d["label"]
    # Model-based residual risk combined with realized error in the paired training cell.
    bce = -np.log(np.where(label, p, 1 - p))
    err = abs(median - (8000 + 16000 * d["unit"][:, 4]))
    return np.column_stack(
        (0.65 * (entr(p) + entr(1 - p)) + 0.35 * bce, (0.65 * scale + 0.35 * err) / 8000)
    )


def next_values(obs, f, d, mask, noise):
    loss = np.full((len(f), 8, 2), np.nan)
    for j in range(1, 9):
        ids = np.flatnonzero(~mask[:, j])
        if not len(ids):
            continue
        new = mask[ids].copy()
        new[:, j] = True
        post = obs.estimates("diffusion", f[ids], new, noise[ids], 0)
        loss[ids, j - 1] = costs(post, {k: d[k][ids] for k in ("unit", "label")})
    return loss


def masked_network(x, loss, cell):
    usable = np.isfinite(loss)
    centered = loss - np.nanmean(loss, axis=1, keepdims=True)
    y = np.column_stack((np.nan_to_num(centered / np.nanstd(centered)), usable))
    ids = np.unique(cell)
    train_cells = np.random.default_rng(84209).permutation(ids)[: round(0.85 * len(ids))]
    tr = np.isin(cell, train_cells)
    torch.manual_seed(1679)
    net = NormalizedMLP(torch.from_numpy(x[tr]), 8, width=48)

    def obj(m, a, b):
        v, mask = b.split(8, dim=1)
        return ((m(a) - v).square() * mask).sum() / mask.sum()

    net, _ = optimize(net, x[tr], y[tr], x[~tr], y[~tr], obj, 1679, epochs=90, batch=128)
    return net.state_dict()


def freeze(run, art):
    d = read(run, "design")
    obs = Observers(art)
    f = encode(view(d, FULL), obs.pca)
    rng = np.random.default_rng(36109)
    noise = rng.standard_normal((len(f), 48, 6)).astype(np.float32)
    x, y = [], []
    for k in range(1, MAX_PULSES):
        mask = schedule_masks(len(f), k, rng)
        p = obs.estimates("diffusion", f, mask, noise, 0)
        x.append(policy_x(f, mask, p))
        y.append(next_values(obs, f, d, mask, noise))
    xx, yy = np.concatenate(x), np.concatenate(y)
    state = {"policies": {}, "fixed": {}}
    for gi, g in enumerate(GOALS):
        state["policies"][g] = masked_network(xx, yy[:, :, gi], np.tile(np.arange(len(f)), len(x)))
        seq = [0]
        # Greedy unconditional schedule optimized on development outcomes for this same posterior.
        for step in range(1, MAX_PULSES):
            mask = np.zeros(f.shape[:2], bool)
            mask[:, seq] = True
            if step == 1:
                loss = y[0]
            else:
                loss = next_values(obs, f, d, mask, noise)
            avail = np.flatnonzero(~mask[0, 1:])
            seq.append(int(1 + avail[loss[:, avail, gi].mean(0).argmin()]))
        state["fixed"][g] = seq
    torch.save(state, art / "sequential-policy.pt")
    print("frozen schedules", state["fixed"], flush=True)


def trajectories(obs, data, state, seed):
    f = encode(view(data, FULL), obs.pca)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(f), 128, 6)).astype(np.float32)
    shuffle = rng.random((len(f), 8)).argsort(1) + 1
    out = {}
    for goal in GOALS:
        net = get_net(state["policies"][goal])
        for policy in POLICIES:
            key = f"{goal}/{policy}"
            mask = np.zeros(f.shape[:2], bool)
            choice = np.zeros(len(f), int)
            history = []
            results = {m: [] for m in MODELS}
            for t in range(MAX_PULSES):
                if np.any(mask[np.arange(len(f)), choice]):
                    raise ValueError("Reused waveform")
                mask[np.arange(len(f)), choice] = True
                history.append(choice.copy())
                for m in MODELS:
                    results[m].append(obs.estimates(m, f, mask, noise, seed + t))
                if t == MAX_PULSES - 1:
                    break
                if policy == "fixed":
                    choice = np.full(len(f), state["fixed"][goal][t + 1])
                elif policy == "random":
                    choice = shuffle[:, t]
                else:
                    utility = score_actions(net, policy_x(f, mask, results["diffusion"][-1]))
                    choice = 1 + np.where(mask[:, 1:], np.inf, utility).argmin(1)
            out[key + "/paths"] = np.stack(history, axis=1)
            out.update({key + "/" + m: np.stack(xs, axis=1) for m, xs in results.items()})
    return out


def nonconformity(pred, data, goal):
    if goal == "class":
        return np.where(data["label"][:, None] == 1, 1 - pred[:, :, 0], pred[:, :, 0])
    area = 8000 + 16000 * data["unit"][:, 4, None]
    return abs(area - pred[:, :, 1]) / pred[:, :, 2]


def quantile(maxima, level):
    """Order ceil((n+1)*coverage), with conventional infinity if the rank exceeds n."""
    rank = int(np.ceil((len(maxima) + 1) * level))
    return float(np.partition(maxima, rank - 1)[rank - 1]) if rank <= len(maxima) else float("inf")


def calibrate(data, forecast):
    qs = {}
    for goal in GOALS:
        for policy in POLICIES:
            for method in MODELS:
                key = f"{goal}/{policy}/{method}"
                maximum = nonconformity(forecast[key], data, goal).max(1)
                qs[key] = {str(round(100 * l)): quantile(maximum, l) for l in LEVELS}
    return qs


def stop(pred, data, goal, q, tolerance):
    p, median, sd = np.moveaxis(pred, -1, 0)
    if goal == "class":
        keep0 = p <= q
        keep1 = (1 - p) <= q
        reached = keep0 ^ keep1
        accurate = keep1 == data["label"][:, None]
    else:
        reached = q * sd <= tolerance
        accurate = abs(median - (8000 + 16000 * data["unit"][:, 4, None])) <= q * sd
    success = reached.any(1)
    first = np.where(success, reached.argmax(1) + 1, MAX_PULSES + 1)
    at_stop = accurate[np.arange(len(pred)), np.minimum(first, MAX_PULSES) - 1]
    return first, success, at_stop


def score(data, forecast, qs):
    report = {}
    per_cell = {}
    for goal in GOALS:
        for l in LEVELS:
            for tolerance in [0] if goal == "class" else [2500, 4000]:
                setting = f"{goal}-{round(100 * l)}" + (f"-{tolerance}" if tolerance else "")
                methods = {}
                for policy in POLICIES:
                    for method in MODELS:
                        base = f"{goal}/{policy}/{method}"
                        pred = forecast[base]
                        q = qs[base][str(round(l * 100))]
                        first, success, accurate = stop(pred, data, goal, q, tolerance)
                        label = f"{policy}/{method}"
                        per_cell[setting + "/" + label] = first
                        correct = int((success & accurate).sum())
                        nstop = int(success.sum())
                        methods[label] = {
                            "q": q,
                            "restricted_mean": float(np.minimum(first, MAX_PULSES).mean()),
                            "penalized_mean": float(first.mean()),
                            "cumulative": [float((first <= t).mean()) for t in range(1, 6)],
                            "never": float((~success).mean()),
                            "stopped": nstop,
                            "correct": correct,
                            "conditional_accuracy": correct / nstop if nstop else None,
                            "simultaneous_coverage": float(
                                (nonconformity(pred, data, goal).max(1) <= q).mean()
                            ),
                        }
                stem = setting + "/"
                pairs = {
                    m: paired(per_cell[stem + "adaptive/" + m] - per_cell[stem + "fixed/" + m])
                    for m in MODELS
                }
                for m in ("MDN5", "bank", "direct"):
                    pairs["diffusion-minus-" + m] = paired(
                        per_cell[stem + "adaptive/diffusion"] - per_cell[stem + "adaptive/" + m]
                    )
                report[setting] = {"methods": methods, "penalized_paired": pairs}
    return report, per_cell


def run_stage(stage, run, art, doc):
    obs = Observers(art)
    state = torch.load(art / "sequential-policy.pt", weights_only=True)
    if stage == "calibrate":
        d = read(run, "stopping-cal")
        forecasts = trajectories(obs, d, state, 54197)
        np.savez_compressed(run / "calibration-paths.npz", label=d["label"], **forecasts)
        qs = calibrate(d, forecasts)
        (art / "stopping-thresholds.json").write_text(json.dumps(qs, indent=2) + "\n")
        return
    qs = json.loads((art / "stopping-thresholds.json").read_text())
    for split, seed in (("test", 54721), ("repeat", 55001)):
        d = read(run, split)
        forecasts = trajectories(obs, d, state, seed)
        report, rows = score(d, forecasts, qs)
        (doc / f"stopping-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            doc / f"stopping-{split}.npz",
            label=d["label"],
            area=8000 + 16000 * d["unit"][:, 4],
            **forecasts,
            **{"stop/" + k: v for k, v in rows.items()},
        )
        print("stopping", split, report["class-90"]["penalized_paired"]["diffusion"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "calibrate", "score"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.stage == "freeze":
        freeze(a.run, a.art)
    else:
        run_stage(a.stage, a.run, a.art, a.doc)
