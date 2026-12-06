"""Sample a blind joint posterior or evaluate frozen networks on a simulator bank."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

from .frontier_design_shift import energy
from .joint_input_data import ART, HIGH, LOW, NAMES, RUN, features, physical, probe, recording
from .joint_input_fit import SEEDS, STUDENTS, input_view, load
from .models import transport

DRAWS = 128
MC_SEED = 290317
PROBES = 128


def bank(path):
    with np.load(path) as archive:
        return {k: archive[k] for k in archive.files}


@torch.inference_mode()
def student_draws(net, x, noise):
    context = x.repeat_interleave(noise.shape[1], dim=0)
    z = net(noise.flatten(0, 1), context).reshape_as(noise)
    return torch.special.ndtr(z.double()).numpy()


def sample_voltage(voltage, art=ART, seed=71, draws=DRAWS, mc_seed=MC_SEED):
    x, _ = features(voltage)
    net = load(art, seed)["one-step"]
    rng = torch.Generator().manual_seed(mc_seed)
    noise = torch.randn(1, draws, len(NAMES), generator=rng)
    return physical(student_draws(net, torch.from_numpy(x[None]), noise)[0])


def local_abc(train, x):
    # A common 128-neighbor acceptance set for both forms of ABC.
    mean = train["full"].mean(axis=0, dtype=np.float64)
    scale = train["full"].std(axis=0, dtype=np.float64).clip(1e-6)
    library = (train["full"] - mean) / scale
    query = (x - mean) / scale
    tree = cKDTree(library)
    _, indices = tree.query(query, k=DRAWS)
    raw = train["unit"][indices]
    latent = ndtri(raw.clip(1e-10, 1 - 1e-10))
    adjusted = np.empty_like(raw)
    ridge = np.eye(library.shape[1]) * 0.1 * DRAWS
    for i, ids in enumerate(indices):
        delta = library[ids] - query[i]
        centered = delta - delta.mean(axis=0)
        beta = np.linalg.solve(centered.T @ centered + ridge, centered.T @ latent[i])
        adjusted[i] = ndtr(latent[i] - delta @ beta)
    return raw, adjusted


@torch.inference_mode()
def posterior(nets, data, train, stress):
    torch.manual_seed(MC_SEED + 1)
    n = len(data["full"])
    noise = torch.randn(n, DRAWS, 7, generator=torch.Generator().manual_seed(MC_SEED))
    yield "prior", torch.special.ndtr(noise.double()).numpy()
    raw, adjusted = local_abc(train, data["full"])
    yield "abc", raw
    yield "adjusted-abc", adjusted
    names = ("one-step", "scratch") if stress else STUDENTS
    for name in names:
        x = torch.from_numpy(input_view(data, name))
        d = 3 if name in ("known-rates", "blind-cell") else 7
        yield (
            name,
            np.concatenate(
                [
                    student_draws(nets[name], xx, zz[:, :, :d])
                    for xx, zz in zip(x.split(32), noise.split(32), strict=True)
                ]
            ),
        )
    x = torch.from_numpy(data["full"])
    flow = [
        torch.special.ndtr(nets["flow"].sample((DRAWS,), condition=c).double())
        .transpose(0, 1)
        .numpy()
        for c in x.split(32)
    ]
    yield "flow", np.concatenate(flow)
    if not stress:
        chunks = []
        for xx, zz in zip(x.split(4), noise.split(4), strict=True):
            latent = transport(
                nets["teacher"], zz.flatten(0, 1), xx.repeat_interleave(DRAWS, 0), 32
            )
            chunks.append(torch.special.ndtr(latent.double()).reshape_as(zz).numpy())
        yield "teacher", np.concatenate(chunks)


def rate_combinations(p):
    exc, inh = p[..., [3, 5]], p[..., [4, 6]]
    return np.concatenate((exc - inh, exc + inh), axis=-1)


def marginal(pred, truth):
    lo, med, hi = np.quantile(pred, [0.05, 0.5, 0.95], axis=1)
    return {"ae": np.abs(med - truth), "cover": (lo <= truth) & (truth <= hi), "width": hi - lo}


def scores(pred, unit):
    d = pred.shape[-1]
    out = {"cell_energy": energy(pred[:, :, :3], unit[:, :3])}
    truth = LOW[:d] + unit[:, :d] * (HIGH - LOW)[:d]
    params = LOW[:d] + pred * (HIGH - LOW)[:d]
    out.update(marginal(params, truth))
    if d == 7:
        out.update(
            joint_energy=energy(pred, unit), input_energy=energy(pred[:, :, 3:], unit[:, 3:])
        )
        for key, v in marginal(rate_combinations(params), rate_combinations(truth)).items():
            out["rates_" + key] = v
    return out


def intervention(pred, true_counts):
    # ABC draws are sorted by distance. Sample uniformly from the whole ensemble.
    rng = np.random.default_rng(401379)
    slots = np.stack([rng.choice(pred.shape[1], 16, replace=False) for _ in range(PROBES)])
    sampled = pred[np.arange(PROBES)[:, None], slots, :3]
    cells = LOW[:3] + sampled * (HIGH - LOW)[:3]
    seeds = np.random.default_rng(190738).integers(2**31, size=cells.shape[:2])
    counts = np.array(
        [
            [probe(cell, int(seed)) for cell, seed in zip(row, ss, strict=True)]
            for row, ss in zip(cells, seeds, strict=True)
        ]
    )
    return {"counts": counts, **marginal(counts, true_counts)}


def counterexample(data):
    eligible = np.flatnonzero((physical(data["unit"])[:, 3:] <= 800).all(axis=1))[:64]
    distance, counts = [], []
    for i in eligible:
        first, second, shared = recording(data["unit"][i], int(data["seeds"][i]), common_rate=200)
        distance.append(np.abs(first - second).max())
        counts.append(shared.sum())
    if not len(distance) or max(distance) != 0 or min(counts) <= 0:
        raise RuntimeError("Paired counterexample failed")
    return dict(ids=eligible, max_mV=np.array(distance), shared_events=np.array(counts))


def evaluate(root, art, seed):
    torch.set_num_threads(1)
    nets = load(art, seed)
    train = bank(root / "train.npz")
    out = {}
    for split in ("test", "shift"):
        data = bank(root / f"{split}.npz")
        out[split + "/unit"] = data["unit"]
        if split == "test":
            seeds = np.random.default_rng(72483).integers(2**31, size=PROBES)
            true_counts = np.array(
                [
                    probe(cell[:3], int(s))
                    for cell, s in zip(physical(data["unit"][:PROBES]), seeds, strict=True)
                ]
            )
            out["probe/truth"] = true_counts
            out.update({"paired/" + k: v for k, v in counterexample(data).items()})
        for name, p in posterior(nets, data, train, stress=split == "shift"):
            if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise ValueError(f"Invalid posterior for {split}/{name}")
            for key, value in scores(p, data["unit"]).items():
                out[f"{split}/{name}/{key}"] = value
            if split == "test" and name in (
                "prior",
                "adjusted-abc",
                "flow",
                "one-step",
                "known-rates",
            ):
                for key, v in intervention(p, true_counts).items():
                    out[f"probe/{name}/{key}"] = v
            print(seed, split, name, flush=True)
    dest = root / f"eval-{seed}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="mode", required=True)
    ev = cmds.add_parser("evaluate")
    ev.add_argument("--run", type=Path, default=RUN)
    sm = cmds.add_parser("sample")
    sm.add_argument("--voltage", type=Path, required=True)
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--draws", type=int, default=DRAWS)
    sm.add_argument("--mc-seed", type=int, default=MC_SEED)
    for parser in (ev, sm):
        parser.add_argument("--seed", type=int, choices=SEEDS, default=71)
        parser.add_argument("--artifacts", type=Path, default=ART)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.mode == "evaluate":
        evaluate(args.run, args.artifacts, args.seed)
    else:
        if args.draws < 1:
            cli.error("--draws must be positive")
        p = sample_voltage(
            np.load(args.voltage), args.artifacts, args.seed, args.draws, args.mc_seed
        )
        np.savez_compressed(args.out, params=p, names=np.array(NAMES))
