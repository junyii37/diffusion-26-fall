"""Equal-horizon confirmation and ablations for a fully fixed or responsive third current."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .closed_loop import (
    Controller,
    conditional_curves,
    expected_error,
    fast_information,
    information,
    interpolate,
    layout_choice,
    plan_two,
)
from .closed_loop_data import Reveal, split_currents
from .closed_loop_fit import ART, DOC, RUN
from .closed_loop_eval import cases
from .closed_loop_report import paired


def evaluate(root, art, doc, old, inventory):
    ctrl = Controller(art, 71)
    cohorts = cases(root, old, inventory)
    del cohorts["simulation"]
    with np.load(root / "horizon.npz") as z:
        cohorts["independent"] = [
            (str(i), str(i), z["amps"], c, None) for i, c in enumerate(z["counts"])
        ]
    modes = ("rolling", "freeze-after-one", "fixed-second")
    summary = {}
    raw = {}
    plans = {}
    max_mi_error = 0.0
    disagree = 0
    decisions = 0
    for name, cells in cohorts.items():
        rows = []
        paths = []
        fixed_errors = []
        fixed_paths = []
        for idx, (_, _, amp, counts, _) in enumerate(cells):
            x = amp / amp[-1]
            q, h = split_currents(x)
            first = layout_choice(x, q, 0.25)
            if tuple(x) not in plans:
                plans[tuple(x)] = plan_two(x, q, h, interpolate(ctrl.grid, ctrl.curves, x), first)
            fixed = plans[tuple(x)]
            fixed_paths.append(fixed)
            rf = Reveal(q, counts)
            for j in fixed:
                rf.read(j)
            sort = np.array(sorted(rf.history))
            fixed_errors.append(
                abs(np.interp(x[h], x[sort], [rf.history[j] for j in sort]) - counts[h]).mean()
            )
            err = np.zeros((2, 3))
            selected = np.zeros((2, 3, 3), dtype=int)
            for mi, method in enumerate(("one-step", "bank")):
                initial = Reveal(q, counts)
                y = np.array([initial.read(first)])
                _, cs = ctrl.posterior(method, x, np.array([first]), y, 270081 + idx * 11)
                po = conditional_curves(x, cs, np.array([first]), y)
                active = plan_two(x, q, h, po, first)
                for ai, mode in enumerate(modes):
                    port = Reveal(q, counts)
                    path = [first, fixed[1] if mode == "fixed-second" else active[1]]
                    for j in path:
                        port.read(j)
                    seen = np.array(sorted(port.history))
                    y2 = np.array([port.history[j] for j in seen])
                    if mode == "freeze-after-one":
                        last = active[2]
                    else:
                        _, cs2 = ctrl.posterior(method, x, seen, y2, 270082 + idx * 11)
                        avail = np.setdiff1d(q, seen)
                        last = avail[np.argmin(expected_error(x, cs2, seen, y2, avail, h))]
                        ref = information(cs2[:, avail])
                        fast = fast_information(cs2[:, avail])
                        max_mi_error = max(max_mi_error, float(np.max(abs(ref - fast))))
                        disagree += int(np.argmax(ref) != np.argmax(fast))
                        decisions += 1
                    port.read(last)
                    path.append(last)
                    selected[mi, ai] = path
                    s = np.array(sorted(port.history))
                    forecast = np.interp(x[h], x[s], [port.history[j] for j in s])
                    err[mi, ai] = np.mean(abs(forecast - counts[h]))
            rows.append(err)
            paths.append(selected)
        errors = np.array(rows)
        base = np.array(fixed_errors)
        paths = np.array(paths)
        gs = [c[1] for c in cells]
        item = {"n": len(base), "static": float(base.mean())}
        for mi, m in enumerate(("one-step", "bank")):
            for pi, p in enumerate(modes):
                item[m + "/" + p] = {
                    "mae": float(errors[:, mi, pi].mean()),
                    "minus_static": paired(errors[:, mi, pi] - base, gs),
                }
            item[m + "/replanning_minus_frozen"] = paired(errors[:, mi, 0] - errors[:, mi, 1], gs)
            item[m + "/third_action_changed"] = float(
                np.mean(paths[:, mi, 0, 2] != paths[:, mi, 1, 2])
            )
        summary[name] = item
        raw[name + "/fixed_mae"] = base
        raw[name + "/fixed_paths"] = fixed_paths
        raw[name + "/mae"] = errors
        raw[name + "/paths"] = paths
    summary["numerical_EIG_check"] = {
        "decisions": decisions,
        "disagreements": disagree,
        "max_abs_nats": max_mi_error,
    }
    (doc / "horizon.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(doc / "horizon-scores.npz", **raw)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--run", type=Path, default=RUN)
    c.add_argument("--doc", type=Path, default=DOC)
    c.add_argument("--artifacts", type=Path, default=ART)
    c.add_argument("--old", type=Path, default=Path("runs/cross-current"))
    c.add_argument("--inventory", type=Path, default=Path("runs/frontier"))
    a = c.parse_args()
    torch.set_num_threads(1)
    evaluate(a.run, a.artifacts, a.doc, a.old, a.inventory)
