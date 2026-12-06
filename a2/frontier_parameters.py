"""Compare matched posterior samplers against fresh simulator parameter truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .cross_current_audit import audit_curve, draw
from .cross_current_data import cohort
from .cross_current_fit import context, get_sampler
from .cross_current_score import write_json
from .frontier_data import DOCS, ROOT, allen
from .frontier_flow import load_flow
from .frontier_inverse import bank, interpolation
from .frontier_proposals import FROZEN
from .models import builders


@torch.no_grad()
def experiment(root, base, out):
    torch.set_num_threads(1)
    initial = [r for r in cohort(base) if r["dev"]]
    physical = np.array([r["x"][r["cal"]] / r["x"][-1] for r in initial])
    train, _ = allen(root, arms=("train",))
    archive = np.array([c.amp[c.cal] / c.amp[-1] for c in train])
    state = torch.load(FROZEN / "posterior-71.pt", weights_only=True, map_location="cpu")
    _, builder = builders()
    teacher = builder(state["example_z"], state["example_x"])
    teacher.load_state_dict(state["teacher"])
    nets = {"teacher": teacher.eval(), "one-step": get_sampler(FROZEN, 71)}
    flow = load_flow(root / "fits" / "flow.pt")
    _, points = bank()
    rng = np.random.default_rng(116023)
    report = {}
    output = {}
    for name, design in (("original", physical), ("new-training-designs", archive)):
        true = rng.random((384, 9))
        amps = design[rng.integers(len(design), size=len(true))]
        seeds = rng.integers(2**32, size=len(true))
        with ProcessPoolExecutor(max_workers=2) as pool:
            y = np.stack(list(pool.map(audit_curve, zip(true, amps, seeds), chunksize=8)))
        x = context(amps, y)
        samples = draw(nets, x, 41791)
        torch.manual_seed(11599)
        z = flow.sample((128,), condition=torch.tensor(x))
        samples["MAF"] = torch.special.ndtr(z.double()).numpy().transpose(1, 0, 2)
        abc = []
        for a, counts in zip(amps, y):
            curves = interpolation(a)
            ids = np.argsort(abs(curves - counts).mean(1), kind="stable")[:64]
            abc.append(points[rng.choice(ids, 128, replace=True)])
        samples["ABC"] = np.stack(abc)
        scored = {}
        errors = {}
        output[name + "-true"] = true
        output[name + "-currents"] = amps
        output[name + "-counts"] = y
        for k, p in samples.items():
            # Independent pairs give an unbiased sample estimator of the pair term.
            es = np.linalg.norm(p - true[:, None, :], axis=2).mean(1) - 0.5 * np.linalg.norm(
                p[:, ::2] - p[:, 1::2], axis=2
            ).mean(1)
            lo, hi = np.quantile(p, [0.05, 0.95], axis=1)
            mae = np.abs(np.median(p, axis=1) - true).mean(0)
            scored[k] = {
                "energy": float(es.mean()),
                "coverage90": float(((true >= lo) & (true <= hi)).mean()),
                "width90": float((hi - lo).mean()),
                "sodium_mae": float(mae[0]),
                "potassium_mae": float(mae[1]),
            }
            errors[k] = es
            output[name + "-" + k + "-energy"] = es
        idx = np.random.default_rng(18837).integers(len(true), size=(10000, len(true)))
        contrasts = {}
        for k in ("MAF", "ABC", "teacher", "prior"):
            diff = errors["one-step"] - errors[k]
            contrasts["one-step minus " + k] = {
                "mean": float(diff.mean()),
                "ci95": np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
            }
        report[name] = {"records": len(true), "draws": 128, "methods": scored, "paired": contrasts}
    write_json(out / "parameter-results.json", report)
    np.savez_compressed(out / "parameter-scores.npz", **output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=DOCS)
    args = cli.parse_args()
    experiment(args.run, args.design, args.out)
