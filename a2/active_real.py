"""Empirical mixture-of-Gaussian-process control for retrospective three-current prediction and design."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr
from sklearn.mixture import GaussianMixture

from .active_data import ART, DOC
from .closed_loop import interpolate, layout_choice, plan_two
from .closed_loop_data import Reveal, split_currents
from .closed_loop_eval import real_cases
from .closed_loop_report import paired
from .frontier_data import ROOT, allen
from .frontier_external import external

GRID = np.linspace(0, 1, 25)


def prior(cells, k):
    curves = np.stack([np.log1p(np.interp(GRID, c.amp / c.amp[-1], c.counts)) for c in cells])
    u, s, _ = np.linalg.svd(curves - curves.mean(0), full_matrices=False)
    scores = u[:, :5] * s[:5]
    groups = GaussianMixture(k, reg_covar=0.02, random_state=7189, n_init=3).fit_predict(scores)
    levels, means, covs = [], [], []
    for j in range(k):
        a = curves[groups == j]
        levels.append(len(a) / len(curves))
        means.append(a.mean(0))
        covs.append(0.9 * np.cov(a.T) + 0.1 * np.cov(curves.T) + 0.005 * np.eye(len(GRID)))
    return {"weights": np.asarray(levels), "mu": np.stack(means), "cov": np.stack(covs)}


def initial(state, x):
    w = interpolate(GRID, np.eye(len(GRID)), x).T
    return state["weights"], state["mu"] @ w.T, w @ state["cov"] @ w.T


def update(prior, ids, y, noise):
    w, mu, k = prior
    cross = k[:, :, ids]
    c = cross[:, ids, :] + noise**2 * np.eye(len(ids))
    inv = np.linalg.inv(c)
    err = np.log1p(y) - mu[:, ids]
    logw = np.log(w) - 0.5 * (
        (err[:, None, :] @ inv @ err[:, :, None])[:, 0, 0] + np.linalg.slogdet(c)[1]
    )
    post = np.exp(logw - logsumexp(logw))
    return (
        post,
        mu + (cross @ inv @ err[:, :, None])[:, :, 0],
        k - cross @ inv @ cross.transpose(0, 2, 1),
    )


def median(state):
    w, mu, k = state
    sd = k.diagonal(axis1=1, axis2=2).clip(1e-6) ** 0.5
    lo, hi = (mu - 8 * sd).min(0), (mu + 8 * sd).max(0)
    for _ in range(23):
        mid = (lo + hi) / 2
        mass = (w[:, None] * ndtr((mid - mu) / sd)).sum(0)
        lo, hi = np.where(mass < 0.5, mid, lo), np.where(mass < 0.5, hi, mid)
    return np.maximum(np.expm1((lo + hi) / 2), 0)


def sample(state, rng, n=128):
    w, mu, cov = state
    idx = rng.choice(len(w), n, p=w)
    out = np.empty((n, mu.shape[1]))
    for j in np.unique(idx):
        rows = idx == j
        vals, v = np.linalg.eigh(cov[j])
        out[rows] = (
            mu[j] + (rng.standard_normal((sum(rows), len(vals))) * np.sqrt(vals.clip(0))) @ v.T
        )
    return np.maximum(np.expm1(out.clip(-6, 8)), 0)


def freeze(art):
    train, _ = allen(ROOT, arms=("train",))
    dev, _ = allen(ROOT, arms=("dev",))
    assert {c.donor for c in train}.isdisjoint(c.donor for c in dev)
    best = np.inf
    grid = {}
    for k in (1, 4, 8):
        s = prior(train, k)
        for noise in (0.10, 0.25, 0.5):
            err = []
            for c in dev:
                x = c.amp / c.amp[-1]
                post = update(initial(s, x), c.cal, c.counts[c.cal], noise)
                err.append(abs(median(post)[c.held] - c.counts[c.held]).mean())
            val = np.mean(err)
            grid[f"{k}-{noise}"] = val
            if val < best:
                best = val
                cfg = {**s, "noise": noise, "k": k}
    np.savez_compressed(art / "real-process.npz", **cfg)
    (art / "real-development.json").write_text(json.dumps(grid, indent=2) + "\n")


def read_old():
    with gzip.open("docs/frontier/blind-forecasts.json.gz", "rt") as src:
        return {r["record"]: r for r in json.load(src)}


def evaluate(art, doc):
    with np.load(art / "real-process.npz") as z:
        cfg = dict(z)
    sources = real_cases(Path("runs/cross-current"), ROOT)
    part, _ = allen(ROOT, arms=("partial-test",))
    sources["allen-partial"] = [(c.key, c.donor, c.amp, c.counts, None) for c in part]
    sources["iSteps"] = [
        (c.key, c.donor, c.amp, c.counts, None) for c in external(ROOT, anchor_only=False)
    ]
    published = read_old()
    from .cross_current_data import split

    raw, report = {}, {}
    for cohort, items in sources.items():
        errors, groups = {}, []

        def add(k, v, store=errors):
            store.setdefault(k, []).append(v)

        for key, group, amp, y, _ in items:
            x = amp / amp[-1]
            q, h = split_currents(x)
            first = layout_choice(x, q, 0.25)
            dist = initial(cfg, x)
            # Hold the preplanned schedule fixed across cells sharing a current layout.
            bank = sample(dist, np.random.default_rng(13897), 256)
            fixed = plan_two(x, q, h, bank, first)
            groups.append(group)

            for rule in ("fixed", "adaptive"):
                port = Reveal(q, y)
                j = first
                for t in range(3):
                    port.read(j)
                    seen = np.array(sorted(port.history))
                    observed = np.array([port.history[s] for s in seen])
                    post = update(dist, seen, observed, cfg["noise"])
                    if t == 2:
                        break
                    if rule == "fixed":
                        j = fixed[t + 1]
                    else:
                        bank = sample(post, np.random.default_rng(13897 + t), 256)
                        bank[:, seen] = observed
                        if t == 0:
                            j = plan_two(x, q, h, bank, first)[1]
                        else:
                            avail = np.setdiff1d(q, seen)

                            options = [np.sort(np.r_[seen, j]) for j in avail]
                            risk = [
                                abs(interpolate(x[s], bank[:, s], x[h]) - bank[:, h]).mean()
                                for s in options
                            ]
                            j = avail[np.argmin(risk)]
                add(rule + "/common", abs(np.interp(x[h], x[seen], observed) - y[h]).mean())
                add(rule + "/process", abs(median(post)[h] - y[h]).mean())
            cal, held = split(len(x))
            pred = median(update(dist, cal, y[cal], cfg["noise"]))
            add("given/process", abs(pred[held] - y[held]).mean())
            add("given/linear", abs(np.interp(x[held], x[cal], y[cal]) - y[held]).mean())
            if key in published:
                r = published[key]
                np.testing.assert_allclose(amp[held], r["held_pA"])
                for name in ("population-GP", "stack-control", "stack-with-diffusion"):
                    if name in r["pred"]:
                        add("given/" + name, abs(np.asarray(r["pred"][name]) - y[held]).mean())
        vals = {k: np.asarray(v) for k, v in errors.items()}
        contrasts = {
            "adaptive-fixed/common": paired(vals["adaptive/common"] - vals["fixed/common"], groups),
            "adaptive-fixed/process": paired(
                vals["adaptive/process"] - vals["fixed/process"], groups
            ),
        }
        for k, value in vals.items():
            if k.startswith("given/") and k != "given/process":
                contrasts["process-minus-" + k] = paired(vals["given/process"] - value, groups)
        raw.update({cohort + "/" + k: v for k, v in vals.items()})
        raw[cohort + "/groups"] = np.asarray(groups)
        report[cohort] = {
            "n": len(items),
            "donors": len(set(groups)),
            "mae": {k: float(v.mean()) for k, v in vals.items()},
            "paired": contrasts,
        }
    (doc / "real-currents.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(doc / "real-currents-scores.npz", **raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    a = p.parse_args()
    if a.stage == "freeze":
        freeze(ART)
    else:
        evaluate(ART, DOC)
