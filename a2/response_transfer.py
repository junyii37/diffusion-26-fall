"""Predict counterfactual short-pulse spiking using the same three observed sweeps."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit, prange, set_num_threads
from scipy.special import ndtr, ndtri
from torch.nn import functional as F

from . import hh
from .active_data import ART as ACTIVE
from .active_data import parameters
from .active_transfer import spline
from .closed_loop_report import paired
from .conditional_bench import Mixture, NormalizedMLP, mixture_fit, optimize
from .spectral_design import spectral
from .spectral_fit import load_diffusion, load_encoder, views
from .waveform_eval import sample_student

ART = Path("artifacts/response-transfer")
DOC = Path("docs/response-transfer")
DURATION = (2, 5, 10)
GRID = (90, 135, 180, 270, 405, 540, 810, 1080, 1620, 2430)
DRAWS = 64
DT = 0.05


@njit(cache=True)
def first_spike(p, current, duration, tail_ms=15.0):
    v = -70.0
    m, h, n, s = hh._rates(v, -60.0, 600.0)[:4]
    steps = round(duration / DT)
    stimulus = 100 * current / p[4]
    for j in range(steps + round(tail_ms / DT)):
        gna = p[0] * m**3 * h
        gk = p[1] * n**4 + p[3] * s
        total = gna + gk + p[2]
        steady = (53 * gna - 107 * gk - 70 * p[2] + (stimulus if j < steps else 0.0)) / total
        v = steady + (v - steady) * np.exp(-DT * total)
        if v >= -10.0:
            return (j + 1) * DT
        a, b, c, d, ra, rb, rc, rd = hh._rates(v, -60.0, 600.0)
        m, h, n, s = (
            a + (m - a) * np.exp(-DT * ra),
            b + (h - b) * np.exp(-DT * rb),
            c + (n - c) * np.exp(-DT * rc),
            d + (s - d) * np.exp(-DT * rd),
        )
    return np.inf


@njit(cache=True)
def spike(p, current, duration, tail_ms=15.0):
    return np.isfinite(first_spike(p, current, duration, tail_ms))


@njit(cache=True, parallel=True)
def fire(bank, currents, durations):
    y = np.empty((len(bank), len(currents)), np.bool_)
    for i in prange(len(bank)):
        for j in range(len(currents)):
            y[i, j] = spike(bank[i], currents[j], durations[j])
    return y


def response(u, currents):
    u = np.asarray(u, dtype=float)
    y = fire(parameters(u.reshape(-1, 5)), np.asarray(currents, dtype=float), np.array(DURATION))
    return y.reshape(*u.shape[:-1], len(DURATION))


@torch.inference_mode()
def context(enc, d):
    order = torch.load(ACTIVE / "spectral-policy.pt", weights_only=True)["fixed"][:3]
    observed = torch.from_numpy(d["f"][:, order])
    e = torch.zeros(len(observed), 9, 64)
    mask = torch.zeros(len(observed), 9, dtype=torch.bool)
    e[:, order] = enc.embed(observed, torch.tensor(order))
    mask[:, order] = True
    return enc.aggregate(e, mask)


def fit_density(kind):
    enc = load_encoder()
    tx, tz = views(enc, "train", 23623)
    vx, vz = views(enc, "valid", 24205)
    u, v = (torch.special.ndtr(z.double()).numpy() for z in (tz, vz))
    if kind == "mdn":
        net, ep = mixture_fit(tx, u, vx, v)
    else:
        torch.manual_seed(71)
        net = spline(tx.numpy(), u)
        net, ep = optimize(
            net,
            tx,
            tz,
            vx,
            vz,
            lambda m, x, y: m.loss(y, condition=x).mean(),
            71,
            epochs=45,
            batch=384,
        )
    torch.save(
        {"state": net.state_dict(), "x": tx[:64].clone(), "u": torch.tensor(u[:64]), "epoch": ep},
        ART / f"{kind}.pt",
    )


def fit_probe():
    train, valid = (spectral(s) for s in ("train", "valid"))
    u = train["unit"][:512, :5]
    rates = np.stack([response(u, [a] * 3).mean(0) for a in GRID])
    ids = np.argmin(abs(rates - 0.5), axis=0)
    currents = np.array(GRID)[ids]
    enc = load_encoder()
    tx, vx = (context(enc, d) for d in (train, valid))
    tr, va = (response(d["unit"][:, :5], currents) for d in (train, valid))
    torch.manual_seed(71)
    pred, epoch = optimize(
        NormalizedMLP(tx, 3),
        tx,
        tr,
        vx,
        va,
        lambda m, x, y: F.binary_cross_entropy_with_logits(m(x), y),
        71,
    )
    with torch.no_grad():
        point = enc.direct(vx)[:, 1:].sigmoid().numpy()
    resid = ndtri(valid["unit"][:, :5].clip(1e-7, 1 - 1e-7)) - ndtri(point.clip(1e-7, 1 - 1e-7))
    torch.save(
        {
            "state": pred.state_dict(),
            "x": tx[:64].clone(),
            "resid": torch.tensor(resid),
            "epoch": epoch,
            "currents": currents.tolist(),
            "prior": rates[ids, np.arange(3)].tolist(),
        },
        ART / "protocol.pt",
    )
    print("training-only choice", currents, "prevalences", rates[ids, np.arange(3)], flush=True)


def predictive_draws(enc, x, seed):
    n = len(x)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 128, 6)).astype("float32")
    samples = sample_student(load_diffusion(), x.numpy(), noise)
    p_sync = (0.5 + (samples[:, :, 5] >= 0.5).sum(1)) / 129
    u = samples[:, :DRAWS, :5]
    yield "diffusion", u, p_sync
    # Independent permutations keep all five empirical marginal distributions exactly unchanged.
    perm = rng.random(u.shape).argsort(axis=1)
    yield "shuffled-diffusion", np.take_along_axis(u, perm, axis=1), p_sync
    direct_head = enc.direct(x).sigmoid().numpy()
    ps = direct_head[:, 0]
    direct = direct_head[:, 1:]
    yield "point", direct[:, None, :], ps
    proj = ndtri(direct.clip(1e-7, 1 - 1e-7))
    resid = torch.load(ART / "protocol.pt", weights_only=True)["resid"].numpy()
    yield (
        "point-residual",
        ndtr(proj[:, None, :] + resid[rng.integers(len(resid), size=(n, DRAWS))]),
        ps,
    )
    for name in ("mdn", "flow"):
        state = torch.load(ART / f"{name}.pt", weights_only=True)
        if name == "mdn":
            model = Mixture(state["x"], 6)
            model.load_state_dict(state["state"])
            draws = model.eval().draws(x, 128, seed)
            yield name, draws[:, :DRAWS, :5], (0.5 + (draws[:, :, 5] >= 0.5).sum(1)) / 129
        else:
            model = spline(state["x"].numpy(), state["u"].numpy())
            model.load_state_dict(state["state"])
            model.eval()
            torch.manual_seed(seed)
            draws = torch.cat(
                [model.sample((128,), condition=c).transpose(0, 1) for c in x.split(64)]
            )
            bank = torch.special.ndtr(draws.double()).numpy()
            yield name, bank[:, :DRAWS, :5], (0.5 + (bank[:, :, 5] >= 0.5).sum(1)) / 129


@torch.inference_mode()
def score(split, seed):
    d = spectral("spectral-" + split)
    enc = load_encoder()
    x = context(enc, d)
    cfg = torch.load(ART / "protocol.pt", weights_only=True)
    truth = response(d["unit"][:, :5], cfg["currents"])
    head = NormalizedMLP(cfg["x"], 3)
    head.load_state_dict(cfg["state"])
    preds = {
        "prior": np.broadcast_to(cfg["prior"], truth.shape),
        "target-trained": head.eval()(x).sigmoid().numpy(),
    }
    elapsed = {}
    psync = {}
    for name, bank, mechanism in predictive_draws(enc, x, seed):
        psync[name] = mechanism
        if name in ("point", "diffusion"):
            key = "direct" if name == "point" else name
            with np.load(f"docs/active-inference/spectral-{split}.npz") as archived:
                np.testing.assert_allclose(mechanism, archived["fixed/" + key][:, 2], atol=1e-6)

        tic = perf_counter()
        preds[name] = response(bank, cfg["currents"]).mean(1)
        elapsed[name] = perf_counter() - tic
    loss = {k: (p - truth) ** 2 for k, p in preds.items()}
    report = {
        "n": len(x),
        "currents_pA": cfg["currents"],
        "duration_ms": DURATION,
        "actual_rate": truth.mean(0).tolist(),
        "original_class_accuracy": {
            k: float(((v >= 0.5) == d["label"]).mean()) for k, v in psync.items()
        },
        "forward_batch_seconds": elapsed,
        "methods": {},
    }
    for k, p in preds.items():
        main = p[:, 1]
        which = np.minimum((main * 10).astype(int), 9)
        bins = []
        for j in np.unique(which):
            idx = which == j
            bins.append([int(idx.sum()), float(main[idx].mean()), float(truth[idx, 1].mean())])
        report["methods"][k] = {
            "brier": loss[k].mean(0).tolist(),
            "accuracy": ((p >= 0.5) == truth).mean(0).tolist(),
            "paired_diffusion_minus": paired(loss["diffusion"][:, 1] - loss[k][:, 1]),
            "reliability_5ms": bins,
        }
    save = DOC / f"{split}.json"
    save.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        DOC / f"{split}.npz",
        truth=truth,
        **preds,
        **{"mechanism/" + k: v for k, v in psync.items()},
    )
    print(split, [(k, round(a[:, 1].mean(), 4)) for k, a in loss.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("mdn", "flow", "probe", "test", "repeat"))
    args = p.parse_args()
    torch.set_num_threads(1)
    set_num_threads(3)
    if args.stage in ("mdn", "flow"):
        fit_density(args.stage)
    elif args.stage == "probe":
        fit_probe()
    else:
        score(args.stage, {"test": 675793, "repeat": 675797}[args.stage])
