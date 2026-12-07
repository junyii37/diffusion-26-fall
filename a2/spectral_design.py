"""Compare evidence accumulation and query policies at frozen all-cell accuracy targets."""

import argparse
import json
from time import perf_counter_ns

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.special import entr, expit

from .accuracy_budget import GRID, forced, lower, raw_waveforms, time_table
from .active_data import ART, DOC, RUN, read
from .active_design import get_net, score_actions
from .closed_loop_report import paired
from .sequential_stop import masked_network
from .spectral_data import multiscale
from .spectral_fit import load_diffusion, load_encoder
from .waveform_eval import sample_student

POLICIES = ("fixed", "adaptive", "random")
MODELS = ("direct", "diffusion", "additive", "gaussian")


def spectral(split):
    return read(RUN, "spectral-" + split)


def gaussian_state(d):
    f = d["f"]
    mean, sd = f.mean(0), f.std(0).clip(1e-4)
    norm = ((f - mean) / sd).clip(-8, 8)
    _, axes = np.linalg.eigh(norm.reshape(-1, f.shape[-1]).T @ norm.reshape(-1, f.shape[-1]))
    axes = axes[:, -14:].copy()
    z = (norm @ axes).reshape(len(f), -1)
    mu, cov = [], []
    for c in (0, 1):
        y = z[d["label"] == c]
        mu.append(y.mean(0))
        k = np.cov(y.T)
        cov.append(0.93 * k + 0.07 * np.diag(np.diag(k)) + 0.01 * np.eye(len(k)))
    return {"mean": mean, "sd": sd, "axes": axes, "mu": np.stack(mu), "cov": np.stack(cov)}


class Gaussian:
    """Class-conditional joint Gaussian; marginalize unqueried trials analytically."""

    def __init__(self, st):
        self.st = st
        self.cache = {}

    def project(self, f):
        return ((f - self.st["mean"]) / self.st["sd"]).clip(-8, 8) @ self.st["axes"]

    def model(self, key):
        if key not in self.cache:
            acts = (key & 2 ** np.arange(9)) != 0
            idx = np.flatnonzero(np.repeat(acts, self.st["axes"].shape[1]))
            cov = self.st["cov"][:, idx][:, :, idx]
            L = np.linalg.cholesky(cov)
            self.cache[key] = (
                acts,
                self.st["mu"][:, idx],
                L,
                2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1),
            )
        return self.cache[key]

    def logratio(self, z, mask):
        keys = (mask * 2 ** np.arange(9)).sum(1)
        out = np.empty(len(keys))
        for key in np.unique(keys):
            ids = np.flatnonzero(keys == key)
            acts, mu, L, det = self.model(key)
            yy = z[ids][:, acts].reshape(len(ids), -1)
            lp = [
                -0.5
                * (np.square(solve_triangular(L[h], (yy - mu[h]).T, lower=True)).sum(0) + det[h])
                for h in (0, 1)
            ]
            out[ids] = lp[1] - lp[0]
        return out


@torch.inference_mode()
def design_features(encoder, e, mask):
    x = encoder.aggregate(e, torch.as_tensor(mask))
    return np.column_stack((x.numpy(), mask[:, 1:])).astype(np.float32)


@torch.inference_mode()
def rewards(net, e, mask, label):
    result = np.full((len(e), 8), np.nan)
    for j in range(1, 9):
        ids = np.flatnonzero(~mask[:, j])
        if not len(ids):
            continue
        m = mask[ids].copy()
        m[:, j] = True
        p = (
            net.direct(net.aggregate(e[ids], torch.from_numpy(m)))[:, 0]
            .sigmoid()
            .clamp(1e-6, 1 - 1e-6)
            .numpy()
        )
        result[ids, j - 1] = 0.6 * (entr(p) + entr(1 - p)) - 0.4 * np.log(
            np.where(label[ids], p, 1 - p)
        )
    return result


@torch.inference_mode()
def training_rows(net, d):
    e = net.embed(torch.from_numpy(d["f"]))
    rng = np.random.default_rng(80701)
    n = len(e)
    xx, yy = [], []
    for k in range(1, 9):
        rank = rng.random((n, 8)).argsort(1).argsort(1)
        mask = np.column_stack((np.ones(n, bool), rank < k - 1))
        xx.append(design_features(net, e, mask))
        yy.append(rewards(net, e, mask, d["label"]))
    seq = [0]
    for depth in range(1, 9):
        mask = np.zeros((n, 9), bool)
        mask[:, seq] = True
        loss = yy[0] if depth == 1 else rewards(net, e, mask, d["label"])
        avail = np.flatnonzero(~mask[0, 1:])
        seq.append(int(1 + avail[np.argmin(loss[:, avail].mean(0))]))
    return seq, np.concatenate(xx), np.concatenate(yy)


def freeze():
    encoder = load_encoder()
    d = spectral("design")
    seq, xx, yy = training_rows(encoder, d)
    state = masked_network(xx, yy, np.tile(np.arange(len(d["label"])), 8))
    torch.save({"fixed": seq, "policy": state}, ART / "spectral-policy.pt")
    g = gaussian_state(spectral("train"))
    np.savez_compressed(ART / "spectral-gaussian.npz", **g)
    print("spectral fixed order", seq, flush=True)


@torch.inference_mode()
def trajectory(d, seed):
    enc, gen = load_encoder(), load_diffusion()
    lock = torch.load(ART / "spectral-policy.pt", weights_only=True)
    policy = get_net(lock["policy"])
    with np.load(ART / "spectral-gaussian.npz") as z:
        g = Gaussian(dict(z))
    e = enc.embed(torch.from_numpy(d["f"]))
    z = g.project(d["f"])
    n = len(e)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 128, 6)).astype(np.float32)
    random = rng.random((n, 8)).argsort(1) + 1
    out = {}
    for route in POLICIES:
        action = np.zeros(n, int)
        mask = np.zeros((n, 9), bool)
        ls = {k: [] for k in (*MODELS, "paths")}
        for t in range(9):
            assert not mask[np.arange(n), action].any()
            mask[np.arange(n), action] = True
            m = torch.from_numpy(mask)
            x = enc.aggregate(e, m)
            p = enc.direct(x)[:, 0].sigmoid().numpy()
            draws = sample_student(gen, x.numpy(), noise)
            ls["direct"].append(p)
            ls["diffusion"].append((0.5 + (draws[:, :, 5] >= 0.5).sum(1)) / 129)
            ls["additive"].append((enc.single(e).squeeze(2) * m).sum(1).sigmoid().numpy())
            ls["gaussian"].append(expit(g.logratio(z, mask)))
            ls["paths"].append(action.copy())
            if t < 8:
                if route == "fixed":
                    action = np.full(n, lock["fixed"][t + 1])
                elif route == "random":
                    action = random[:, t]
                else:
                    pred = score_actions(policy, np.column_stack((x.numpy(), mask[:, 1:])))
                    action = 1 + np.where(mask[:, 1:], np.inf, pred).argmin(1)
        out.update({route + "/" + k: np.stack(v, axis=1) for k, v in ls.items()})
    return out


def calibrate():
    d = spectral("spectral-cal")
    paths = trajectory(d, 675791)
    cfg = {}
    # Include near-certainty thresholds for uncalibrated Gaussian or additive likelihood ratios.
    thresholds = np.unique(np.r_[GRID, 1 - 10.0 ** (-np.arange(2, 13, 0.5))])
    for cap in (5, 9):
        for k, p in paths.items():
            if k.endswith("paths"):
                continue
            opts = []
            for cutoff in thresholds:
                t, guess = forced(p[:, :cap], cutoff)
                correct = int((guess == d["label"]).sum())
                opts.append(
                    {
                        "threshold": cutoff,
                        "accuracy": correct / len(p),
                        "lcb": lower(correct, len(p)),
                        "shots": float(t.mean() + 1),
                    }
                )
            good = [o for o in opts if o["lcb"] >= 0.9]
            pick = (
                min(good, key=lambda o: (o["shots"], -o["accuracy"]))
                if good
                else max(opts, key=lambda o: (o["accuracy"], -o["shots"]))
            )
            cfg[f"{cap}/" + k] = {**pick, "eligible": bool(good)}
    np.savez_compressed(RUN / "spectral-cal-paths.npz", **paths)
    (ART / "spectral-workpoints.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("calibrated", sum(o["eligible"] for o in cfg.values()), len(cfg), flush=True)


@torch.inference_mode()
def timing():
    enc, gen = load_encoder(), load_diffusion()
    lock = torch.load(ART / "spectral-policy.pt", weights_only=True)
    policy = get_net(lock["policy"])
    with np.load(ART / "spectral-gaussian.npz") as z:
        g = Gaussian(dict(z))
    d = spectral("spectral-cal")
    with np.load(RUN / "spectral-cal-paths.npz") as z:
        paths = {route: z[route + "/paths"] for route in POLICIES}
    rng = np.random.default_rng(196613)
    times = {}
    for ix, i in enumerate(rng.choice(len(d["label"]), 68, replace=False)):
        raw = raw_waveforms(d, i)
        for route, orders in paths.items():
            for model in MODELS:
                row = []
                code = torch.zeros(1, 9, 64)
                proj = np.zeros((1, 9, 14))
                mask = np.zeros((1, 9), bool)
                single = np.zeros(9)
                for t, action in enumerate(orders[i]):
                    mask[0, action] = True
                    if model == "gaussian":
                        g.model((mask * 2 ** np.arange(9)).sum())
                    start = perf_counter_ns()
                    f = multiscale(raw[action])
                    if model != "gaussian" or route == "adaptive":
                        code[0, action] = enc.embed(
                            torch.from_numpy(f)[None, None], torch.tensor([action])
                        )[0, 0]
                    m = torch.from_numpy(mask)
                    if model in ("direct", "diffusion"):
                        x = enc.aggregate(code, m)
                    if model == "direct":
                        p = float(enc.direct(x)[0, 0].sigmoid())
                    elif model == "diffusion":
                        zz = gen(torch.randn(128, 6), x)[:, 5]
                        p = float((0.5 + (zz >= 0).sum()) / 129)
                    elif model == "additive":
                        single[action] = float(enc.single(code[:, action]).item())
                        p = expit(single.sum())
                    else:
                        st = g.st
                        proj[0, action] = ((f - st["mean"][action]) / st["sd"][action]).clip(
                            -8, 8
                        ) @ st["axes"]
                        p = expit(g.logratio(proj, mask)[0])
                    _ = max(p, 1 - p)
                    mid = perf_counter_ns()
                    if route == "adaptive" and t < 8:
                        x = enc.aggregate(code, m) if model not in ("direct", "diffusion") else x
                        scores = score_actions(policy, np.column_stack((x.numpy(), mask[:, 1:])))
                        int(np.where(mask[:, 1:], np.inf, scores).argmin(1)[0])
                    elif t < 8:
                        int(orders[i, t + 1])
                    end = perf_counter_ns()
                    row.append([(mid - start) / 1e6, (end - mid) / 1e6])
                if ix >= 4:
                    times.setdefault(route + "/" + model, []).append(row)
    np.savez_compressed(DOC / "spectral-runtime.npz", **times)


def score(split, seed):
    d = spectral("spectral-" + split)
    cfg = json.loads((ART / "spectral-workpoints.json").read_text())
    raw = trajectory(d, seed)
    label = d["label"]
    out = {}
    with np.load(DOC / "spectral-runtime.npz") as runtime:
        for key, op in cfg.items():
            cap, route, m = key.split("/")
            method = route + "/" + m
            cap = int(cap)
            p = raw[method][:, :cap]
            t, pred = forced(p, op["threshold"])
            hit = pred == label
            ms = time_table(runtime[method], len(t), 29799)[:, :cap]
            total = ms[np.arange(len(t)), t]
            lb = lower(int(hit.sum()), len(hit))
            budgets = []
            for k in range(1, cap + 1):
                cutoff = 550 * k
                stage = (ms <= cutoff).sum(1) - 1
                correct = (
                    np.where(stage >= 0, p[np.arange(len(p)), np.maximum(stage, 0)] >= 0.5, False)
                    == label
                )
                budgets.append(float(correct.mean()))
                raw[f"correct/{key}/{cutoff}"] = correct
            out[key] = {
                "accuracy": float(hit.mean()),
                "lower95": lb,
                "certified": op["eligible"] and lb >= 0.9,
                "mean_shots": float(t.mean() + 1),
                "mean_total_ms": float(total.mean()),
                "threshold": op["threshold"],
                "at_cap": float((t == cap - 1).mean()),
                "budgets": budgets,
            }
            raw.update({key + "/shots": t + 1, key + "/ms": total, key + "/correct": hit})
    pairs = {}
    for cap in [5, 9]:
        eligible = [k for k, v in out.items() if k.startswith(str(cap) + "/") and v["certified"]]
        if eligible:
            best = min(eligible, key=lambda k: out[k]["mean_total_ms"])
            pairs[str(cap)] = {
                "fastest": best,
                "versus": {k: paired(raw[best + "/shots"] - raw[k + "/shots"]) for k in eligible},
            }
    (DOC / f"spectral-{split}.json").write_text(
        json.dumps({"n": len(label), "methods": out, "paired": pairs}, indent=2) + "\n"
    )
    np.savez_compressed(DOC / f"spectral-{split}.npz", **raw, label=label)
    print("confirmed", split, [(c, v["fastest"]) for c, v in pairs.items()], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "calibrate", "time", "score"))
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.mode == "freeze":
        freeze()
    elif a.mode == "calibrate":
        calibrate()
    elif a.mode == "time":
        timing()
    else:
        score("test", 675793)
        score("repeat", 675797)
