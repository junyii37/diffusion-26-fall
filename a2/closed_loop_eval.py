"""Run equal-budget replay with disjoint query and scoring ports."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist

from .closed_loop import Controller, METHODS, POLICIES, conditional_curves, layout_choice
from .closed_loop_data import Reveal, split_currents
from .closed_loop_fit import ART, RUN, SEEDS
from .cross_current_data import cohort
from .cross_current_human import records
from .frontier_data import allen


def cases(run, old, new):
    with np.load(run / "fresh.npz") as z:
        synth = [
            (str(i), str(i), z["amps"], y, u)
            for i, (y, u) in enumerate(zip(z["counts"], z["units"], strict=True))
        ]
    return {"simulation": synth, **real_cases(old, new)}


def real_cases(old, new):
    first = [(c["cell"], c["cell"], c["x"], c["y"], None) for c in cohort(old) if not c["dev"]]
    cs, _ = allen(new, arms=("complete",))
    second = [(c.key, c.donor, c.amp, c.counts, None) for c in cs]
    human = [
        (c["asset"], c["group"], c["x"], c["count"], None)
        for c in records(old)
        if abs(c["duration"] - 1) <= 0.01
    ]
    return {
        "allen-original": first,
        "allen-complete": second,
        "human-exploratory": human,
    }


def run_case(control, x, pool, held, reveal, truth, case_seed):
    shape = (len(METHODS), len(POLICIES), 3)
    result = {
        k: np.empty(shape + tail)
        for k, tail in (
            ("choice", ()),
            ("read", ()),
            ("common", (len(held),)),
            ("mechanistic", (len(held),)),
        )
    }
    if truth is not None:
        result.update(
            {
                k: np.empty(shape + tail)
                for k, tail in (
                    ("energy", ()),
                    ("parameter_ae", (9,)),
                    ("cover", (9,)),
                    ("width", (9,)),
                )
            }
        )
    for m, method in enumerate(METHODS):
        cache = {}
        for p, policy in enumerate(POLICIES):
            port = reveal()
            j = layout_choice(x, pool, 0.25)
            for step in range(3):
                value = port.read(j)
                result["choice"][m, p, step], result["read"][m, p, step] = j, value
                key = tuple(sorted(port.history))
                seen = np.array(key)
                y = np.array([port.history[i] for i in seen])
                if key not in cache:
                    samples, curves = control.posterior(method, x, seen, y, case_seed + step)
                    stats = {}
                    if truth is not None:
                        lo, median, hi = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
                        stats = {
                            "energy": np.linalg.norm(samples - truth, axis=1).mean()
                            - 0.5 * pdist(samples).mean(),
                            "parameter_ae": abs(median - truth),
                            "cover": (lo <= truth) & (truth <= hi),
                            "width": hi - lo,
                        }
                    pred = np.median(conditional_curves(x, curves, seen, y)[:, held], axis=0)
                    cache[key] = curves, pred, stats
                curves, pred, stats = cache[key]
                for k, v in stats.items():
                    result[k][m, p, step] = v
                result["common"][m, p, step] = np.interp(x[held], x[seen], y)
                result["mechanistic"][m, p, step] = pred
                if step < 2:
                    j = control.choose(policy, x, pool, held, seen, y, curves)
    return result


def evaluate(run, art, old, new, seed):
    torch.set_num_threads(1)
    model = Controller(art, seed)
    for dataset, items in cases(run, old, new).items():
        rows = []
        for index, (key, group, amp, y, u) in enumerate(items):
            query, held = split_currents(amp)
            result = run_case(
                model, amp / amp[-1], query, held, lambda: Reveal(query, y), u, 270081 + index * 11
            )
            # Inspect evaluation responses only after all actions and forecasts.
            for decoder in ("common", "mechanistic"):
                result[decoder + "_mae"] = np.abs(result[decoder] - y[held]).mean(axis=-1)
            result.update(key=key, group=group, amp=amp, held=held, truth=y[held])
            if u is not None:
                result["unit_truth"] = u
            rows.append(result)
        # Only current-grid axes vary with the recording; padding is never scored.
        data = {}
        for k in rows[0]:
            vs = [r[k] for r in rows]
            if k in ("amp", "held", "truth", "common", "mechanistic"):
                width = max(v.shape[-1] for v in vs)
                vs = [
                    np.pad(
                        v.astype(float),
                        [(0, 0)] * (v.ndim - 1) + [(0, width - v.shape[-1])],
                        constant_values=np.nan,
                    )
                    for v in vs
                ]
            data[k] = np.stack(vs)
        dst = run / f"{dataset}-{seed}.npz"
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(dst)
        print(dataset, seed, len(items), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=SEEDS, type=int, default=71)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--old", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--inventory", type=Path, default=Path("runs/frontier"))
    a = cli.parse_args()
    evaluate(a.run, a.artifacts, a.old, a.inventory, a.seed)
