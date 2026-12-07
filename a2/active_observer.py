"""Frozen readouts, information utilities and paired potential outcomes for active design."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import entr
from torch.nn import functional as F

from .active_data import ART, CUTOFFS, RUN, parameters, read, view
from .active_fit import build_views, load_student, prefix_context
from .closed_loop_synapse import individual_loss
from .conditional_bench import Mixture, NormalizedMLP, mixture_fit, optimize
from .waveform_eval import sample_student
from .waveform_fit import context

FULL = "transients"


def fit_readouts(run, art):
    tr, va = (read(run, s) for s in ("train", "valid"))
    for kind in (FULL, "prefix"):
        a, u = build_views(tr, kind, 55232)
        b, v = build_views(va, kind, 55243)
        torch.manual_seed(1841)
        classifier = NormalizedMLP(a, 1)
        ty, vy = (np.tile(d["label"], len(x) // len(d["label"])) for d, x in ((tr, a), (va, b)))
        classifier, epoch = optimize(
            classifier,
            a,
            ty,
            b,
            vy,
            lambda m, x, y: F.binary_cross_entropy_with_logits(m(x)[:, 0], y),
            1841,
        )
        state = {"classifier": classifier.state_dict(), "epoch": epoch, "x": a[:16]}
        if kind == FULL:
            mdn, epoch = mixture_fit(
                a, torch.special.ndtr(u.double()).numpy(), b, torch.special.ndtr(v.double()).numpy()
            )
            state.update(mdn=mdn.state_dict(), mdn_epoch=epoch)
        torch.save(state, art / f"observer-{kind}.pt")


def classifiers(art, kind):
    state = torch.load(art / f"observer-{kind}.pt", weights_only=True, map_location="cpu")
    clf = NormalizedMLP(state["x"], 1)
    clf.load_state_dict(state["classifier"])
    mdn = None
    if kind == FULL:
        mdn = Mixture(state["x"], 5)
        mdn.load_state_dict(state["mdn"])
        mdn.eval()
    return clf.eval(), mdn


@torch.inference_mode()
def probability(clf, x):
    return (
        clf(torch.as_tensor(x, dtype=torch.float32))[:, 0].sigmoid().clamp(1e-6, 1 - 1e-6).numpy()
    )


def posterior_stats(samples, u):
    # Disjoint pairs give unbiased energy/dispersion estimates at a fixed simulation budget.
    n = samples.shape[1] // 2
    spread = 0.5 * np.linalg.norm(samples[:, :n] - samples[:, n:], axis=2).mean(1)
    es = np.linalg.norm(samples - u[:, None], axis=2).mean(1) - spread
    low, med, high = np.quantile(samples, [0.05, 0.5, 0.95], axis=1)
    truth = parameters(u)
    return {
        "energy": es,
        "spread": spread,
        "ae": abs(parameters(med) - truth),
        "cover": (u >= low) & (u <= high),
        "width": parameters(high) - parameters(low),
        "median": parameters(med),
        "low": parameters(low),
        "high": parameters(high),
    }


@torch.inference_mode()
def contrastive(mdn, x, u, label, p):
    """32-way posterior/prior-ratio critic, including the binary background label."""
    z = torch.special.ndtri(torch.as_tensor(u.clip(1e-6, 1 - 1e-6), dtype=torch.float32))
    ids = (np.arange(len(z))[:, None] + np.arange(32)[None, :]) % len(z)
    rows = []
    for start in range(0, len(z), 192):
        idx = ids[start : start + 192]
        w, m, L = mdn.distribution(torch.from_numpy(x[start : start + 192]))
        y = z[idx]
        dy = (y[:, :, None, :] - m[:, None]).permute(0, 2, 3, 1)
        white = torch.linalg.solve_triangular(L, dy, upper=False)
        g = (
            -0.5 * white.square().sum(2)
            - torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(2)[:, :, None]
        )
        ratio = torch.logsumexp(g + w.log_softmax(1)[:, :, None], dim=1) + 0.5 * y.square().sum(2)
        pp = p[start : start + 192, None]
        ratio += torch.as_tensor(
            np.log(2 * np.where(label[idx] == 1, pp, 1 - pp)), dtype=ratio.dtype
        )
        rows.append((torch.logsumexp(ratio, dim=1) - ratio[:, 0]).numpy())
    return np.concatenate(rows)


def belief(samples, p):
    return np.column_stack((samples.mean(1), samples.std(1), p)).astype(np.float32)


def potential(data, art, seed, with_information=False):
    u, label = data["unit"][:, :5], data["label"]
    f = view(data, FULL)
    noise = np.random.default_rng(seed).standard_normal((len(u), 128, 5)).astype(np.float32)
    net = load_student(art, FULL)
    clf, mdn = classifiers(art, FULL)
    rows = []
    for action in range(-1, 8):
        x = context(f, action)
        samples = sample_student(net, x, noise)
        p = probability(clf, x)
        row = posterior_stats(samples, u)
        row.update(
            class_loss=individual_loss(p, label),
            entropy=entr(p) + entr(1 - p),
            correct=(p >= 0.5) == label,
            silent=(data["features"][:, action + 1, 2] + data["features"][:, action + 1, 22]) == 0,
        )
        if with_information:
            row["contrast"] = contrastive(mdn, x, u, label, p)
        if action == -1:
            first_belief = belief(samples, p)
        rows.append(row)
    tables = {k: np.stack([r[k] for r in rows], axis=1) for k in rows[0]}
    tables["belief"] = first_belief
    prefix = load_student(art, "prefix")
    early_clf, _ = classifiers(art, "prefix")
    for i in range(len(CUTOFFS)):
        x = prefix_context(data["early"][:, 0], i)
        samples = sample_student(prefix, x, noise)
        pp = probability(early_clf, x)
        tables[f"belief{i}"] = belief(samples, pp)
        for k, v in posterior_stats(samples, u).items():
            tables[f"early{i}/{k}"] = v
        tables[f"early{i}/class_loss"] = individual_loss(pp, label)
    return tables


def features(data, tables, source="full", cutoff=None):
    if cutoff is None:
        raw, beliefs = view(data, FULL)[:, 0], tables["belief"]
    else:
        raw, beliefs = prefix_context(data["early"][:, 0], cutoff), tables[f"belief{cutoff}"]
    if source == "raw":
        return raw
    if source == "belief":
        return beliefs
    if source != "full":
        raise ValueError(source)
    return np.column_stack((raw, beliefs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train", "development", "test"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.stage == "train":
        fit_readouts(args.run, args.art)
    else:
        parts = ("design", "select") if args.stage == "development" else ("test", "repeat")
        for split in parts:
            seed = {"design": 19117, "select": 19121, "test": 19139, "repeat": 19501}[split]
            out = potential(read(args.run, split), args.art, seed, args.stage == "development")
            np.savez_compressed(args.run / f"outcomes-{split}.npz", **out)
            print("scored observations", split, flush=True)
