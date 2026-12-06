"""Sample the fitted HH parameter mixture for three observed current levels."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import ndtri

from .allen_forecast import NAMES
from .cross_current_fit import context
from .cross_current_score import write_json
from .cross_current_sim import HIGH9, LOW9
from .frontier_condisim import load as load_condisim
from .frontier_data import DOCS
from .frontier_design_fit import ART
from .frontier_design_shift import abc_posteriors, frozen_models
from .frontier_inverse import bank


class HHSampler:
    def __init__(self):
        self.nets, self.flow = frozen_models(ART)
        _, self.unit = bank()
        self.latent = ndtri(self.unit.clip(1e-12, 1 - 1e-12))
        self.weights = json.loads((DOCS / "design-shift-lock.json").read_text())["weights"]

    def enable_reference_mixture(self):
        self.reference_ddpm = load_condisim(ART)
        self.weights["ConDiSim-mixture"] = json.loads(
            (DOCS / "reference-mixture-71.json").read_text()
        )["weights"]

    @torch.no_grad()
    def sample(self, levels, counts, draws, seed, method="diffusion-mixture"):
        levels, counts = np.asarray(levels), np.asarray(counts)
        if levels.shape != (3,) or counts.shape != (3,) or not np.isfinite([levels, counts]).all():
            raise ValueError("Expected three finite currents and three finite counts")
        if min(counts) < 0 or min(levels) < 0 or max(levels) > 1 or np.any(np.diff(levels) <= 0):
            raise ValueError("Use increasing normalized currents in [0, 1] and nonnegative counts")
        if draws < 1:
            raise ValueError("Expected a positive number of posterior samples")
        weights = self.weights[method] if method in self.weights else {method: 1.0}
        rng = np.random.default_rng(seed)
        membership = rng.choice(list(weights), p=list(weights.values()), size=draws)
        x = torch.tensor(context(levels, counts))[None, :]
        out = np.empty((draws, 9))
        for name in weights:
            ix = membership == name
            n = int(ix.sum())
            if n == 0:
                continue
            net_seed = int(rng.integers(2**31))
            if name in ("ABC", "adjusted-ABC"):
                both = abc_posteriors(levels, counts, self.unit, self.latent, rng, n)
                out[ix] = both[int(name == "adjusted-ABC")]
            elif name == "ConDiSim":
                out[ix] = self.reference_ddpm.posterior(x, draws=n, seed=net_seed)[0].clip(0, 1)
            elif name == "MAF":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(net_seed)
                    z = self.flow.sample((n,), condition=x)[:, 0]
                out[ix] = torch.special.ndtr(z.double()).numpy()
            else:
                noise = torch.randn((n, 9), generator=torch.Generator().manual_seed(net_seed))
                z = self.nets[name](noise, x)
                out[ix] = torch.special.ndtr(z.double()).numpy()
        return out


def timing(dest, reference=False):
    from .frontier_design_fit import FAMILIES

    sampler = HHSampler()
    ddpm = load_condisim(ART)
    if reference:
        sampler.enable_reference_mixture()
    with np.load(dest / "replication-truth.npz") as d:
        cases = [
            (amp, y)
            for f in FAMILIES
            for amp, y in zip(d[f + "-currents"][:12], d[f + "-counts"][:12], strict=True)
        ]
    methods = ["one-step", "MAF", "adjusted-ABC", "diffusion-mixture", "ConDiSim"]
    if reference:
        methods = ["diffusion-mixture", "ConDiSim-mixture"]
    times = {k: [] for k in methods}
    rng = np.random.default_rng(70113)
    for i, (amp, y) in enumerate([cases[0], *cases]):
        for method in rng.permutation(methods):
            start = perf_counter_ns()
            if method == "ConDiSim":
                ddpm.posterior(torch.tensor(context(amp, y))[None], draws=128, seed=12031 + i).clip(
                    0, 1
                )
            else:
                sampler.sample(amp, y, 128, 12031 + i, method)
            if i:
                times[method].append((perf_counter_ns() - start) * 1e-6)
    cpu_model = next(
        (
            l.split(":", 1)[1].strip()
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if l.startswith("model name")
        ),
        "unknown",
    )
    write_json(
        dest / ("reference-mixture-latency.json" if reference else "posterior-latency.json"),
        {
            "cpu": cpu_model,
            "torch_threads": torch.get_num_threads(),
            "cases": len(cases),
            "posterior_draws": 128,
            "unit": "ms per recording",
            "warm": True,
            "timings": {
                k: {
                    "median": float(np.median(v)),
                    "q25": float(np.quantile(v, 0.25)),
                    "q75": float(np.quantile(v, 0.75)),
                    "per_record": v,
                }
                for k, v in times.items()
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    run = sub.add_parser("sample")
    run.add_argument("--currents", nargs=3, type=float, required=True, help="pA, increasing")
    run.add_argument("--counts", nargs=3, type=float, required=True)
    run.add_argument(
        "--max-current", type=float, required=True, help="Largest current in this protocol (pA)"
    )
    run.add_argument(
        "--method",
        choices=("diffusion-mixture", "ConDiSim-mixture", "one-step"),
        default="diffusion-mixture",
    )
    run.add_argument("--draws", type=int, default=128)
    run.add_argument("--seed", type=int, default=71)
    run.add_argument("--out", type=Path, required=True)
    clock = sub.add_parser("time")
    clock.add_argument("--out", type=Path, default=DOCS)
    clock.add_argument("--reference-mixture", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "time":
        timing(args.out, args.reference_mixture)
    else:
        if not np.isfinite(args.max_current) or args.max_current <= 0:
            cli.error("--max-current must be a positive finite protocol maximum")
        sampler = HHSampler()
        if args.method == "ConDiSim-mixture":
            sampler.enable_reference_mixture()
        unit = sampler.sample(
            np.asarray(args.currents) / args.max_current,
            args.counts,
            args.draws,
            args.seed,
            method=args.method,
        )
        if args.out.suffix != ".npz":
            cli.error("--out must end in .npz")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            unit=unit,
            simulator_coordinates=LOW9 + unit * (HIGH9 - LOW9),
            names=np.array([*NAMES, "log_max_current_density"]),
        )
