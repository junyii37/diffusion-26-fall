"""Independent simulator audit of the nine-dimensional inverse problem and step size."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .cross_current_data import cohort
from .cross_current_fit import SEEDS, context
from .cross_current_score import write_json
from .cross_current_sim import DT, GRID, curve
from .models import EndpointStudent, builders, transport


def audit_curve(args):
    p, cal, seed = args
    rng = np.random.default_rng(seed)
    noise = rng.integers(2**32, size=3)
    d = curve(p, cal, noise)
    return d


@torch.no_grad()
def draw(nets, contexts, seed):
    x = torch.tensor(contexts).repeat_interleave(128, 0)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(x), 9, generator=generator)
    all_draws = {"prior": torch.special.ndtr(noise.double()).numpy().reshape(-1, 128, 9)}
    for k, net in nets.items():
        out = []
        for z, c in zip(noise.split(512), x.split(512)):
            out.append(transport(net, z, c, 32) if k == "teacher" else net(z, c))
        all_draws[k] = torch.special.ndtr(torch.cat(out).double()).numpy().reshape(-1, 128, 9)
    return all_draws


def run(root, dest):
    cs = [r for r in cohort(root) if r["dev"]]
    designs = np.array([c["x"][c["cal"]] / c["x"][-1] for c in cs])
    rng = np.random.default_rng(128239)
    p = rng.uniform(size=(384, 9))
    levels = designs[rng.integers(len(designs), size=len(p))]
    noise = rng.integers(2**32, size=len(p))
    with ProcessPoolExecutor(max_workers=2) as pool:
        counts = np.array(list(pool.map(audit_curve, zip(p, levels, noise), chunksize=8)))
    x = context(levels, counts)
    results = {}
    for seed in SEEDS:
        state = torch.load(root / f"posterior-{seed}.pt", weights_only=True, map_location="cpu")
        _, builder = builders()
        nets = {"teacher": builder(state["example_z"], state["example_x"])}
        for k, subkey in (("teacher", "teacher"), ("endpoint", "endpoint"), ("refined", "student")):
            if k not in nets:
                nets[k] = EndpointStudent(state["example_x"], 9)
            nets[k].load_state_dict(state[subkey])
            nets[k].eval()
        summary = {}
        for name, cloud in draw(nets, x, seed + 442).items():
            lo, hi = np.quantile(cloud, [0.05, 0.95], axis=1)
            es = np.linalg.norm(cloud - p[:, None, :], axis=2).mean(1) - 0.5 * np.linalg.norm(
                cloud[:, ::2] - cloud[:, 1::2], axis=2
            ).mean(1)
            summary[name] = dict(
                coverage90=((lo <= p) & (p <= hi)).mean(0).tolist(),
                width=(hi - lo).mean(0).tolist(),
                energy=float(es.mean()),
            )
        results[seed] = summary
    # Deterministic paired integration comparison removes differences in noise paths.
    # sigma takes its smallest allowed value. These cases do not audit noisy solver convergence.
    delta = []
    interp = []
    for params, obs in zip(p[:64], levels[:64]):
        par = params.copy()
        par[6] = 0
        fixed = np.arange(len(obs)) + 8672
        v = curve(par, obs, fixed)
        fine = curve(par, obs, fixed, dt=DT / 2)
        delta.extend(v - fine)
        interp.extend(v - np.interp(obs, GRID, curve(par, GRID, np.arange(len(GRID)) + 8672)))
    write_json(
        dest / "simulator-audit.json",
        dict(
            records=len(p),
            draws=128,
            results=results,
            mean_abs_step_delta=float(np.mean(abs(np.array(delta)))),
            mean_abs_grid_delta=float(np.mean(abs(np.array(interp)))),
            numerical_records=64,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    p.add_argument("--output", type=Path, default=Path("docs/cross-current"))
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.run, args.output)
