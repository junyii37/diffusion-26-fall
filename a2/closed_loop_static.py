"""Strong fixed schedule optimized on training simulations, plus independent confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .closed_loop import Controller, interpolate, layout_choice, plan_two
from .closed_loop_data import Reveal, split_currents
from .closed_loop_eval import cases
from .closed_loop_fit import ART, DOC, RUN
from .closed_loop_report import paired


def rollout(x, y, q, h, method, ctrl, idx):
    obs = Reveal(q, y)
    j = layout_choice(x, q, 0.25)
    choices = []
    forecasts = []
    for step in range(3):
        obs.read(j)
        choices.append(int(j))
        seen = np.array(sorted(obs.history))
        counts = np.array([obs.history[k] for k in seen])
        forecasts.append(np.interp(x[h], x[seen], counts))
        if step == 2:
            break
        cs = None
        if method in ("eig", "risk"):
            _, cs = ctrl.posterior("one-step", x, seen, counts, 270081 + idx * 11 + step)
        j = ctrl.choose(method, x, q, h, seen, counts, cs)
    return choices, np.array(forecasts)


def run(root, art, doc, old, new):
    ctrl = Controller(art, 71)
    cells = cases(root, old, new)
    with np.load(root / "confirm.npz") as z:
        cells["confirm"] = [
            (str(i), str(i), z["amps"], v, u)
            for i, (v, u) in enumerate(zip(z["counts"], z["units"], strict=True))
        ]
    summary = {}
    raw = {}
    cache = {}
    for name, items in cells.items():
        static = []
        paths = []
        active = []
        other = []
        confirmation_paths = []
        for i, (_, _, amp, y, _) in enumerate(items):
            x = amp / amp[-1]
            q, h = split_currents(x)
            key = tuple(x)
            if key not in cache:
                cache[key] = plan_two(
                    x, q, h, interpolate(ctrl.grid, ctrl.curves, x), layout_choice(x, q, 0.25)
                )
            ids = cache[key]
            paths.append(ids)
            err = []
            port = Reveal(q, y)
            for j in ids:
                port.read(j)
                s = np.array(sorted(port.history))
                pred = np.interp(x[h], x[s], [port.history[t] for t in s])
                err.append(np.abs(pred - y[h]).mean())
            static.append(err)
            if name == "confirm":
                all_err = []
                all_paths = []
                for policy in ("risk", "eig", "fixed", "threshold"):
                    choice, pred = rollout(x, y, q, h, policy, ctrl, i)
                    all_err.append(np.abs(pred - y[h]).mean(-1))
                    all_paths.append(choice)
                active.append(all_err[0])
                other.append(all_err[1:])
                confirmation_paths.append(all_paths)
        static = np.array(static)
        groups = [v[1] for v in items]
        if name == "confirm":
            active = np.array(active)
            other = np.array(other)
            summary[name] = {
                "eig_fixed_threshold": other.mean(0).tolist(),
                "active_minus_original_fixed": paired(active[:, -1] - other[:, 1, -1]),
            }
            raw["confirm/secondary"] = other
            raw["confirm/secondary_paths"] = np.array(confirmation_paths)
        else:
            with np.load(doc / f"scores-{name}.npz") as z:
                active = z["common_mae"][:, :, 0, 3, :].mean(0)
            summary[name] = {}
        raw[name + "/static_path"] = np.array(paths)
        raw[name + "/static_mae"] = static
        raw[name + "/risk_mae"] = active
        summary[name].update(
            static_mae=static.mean(0).tolist(),
            active_mae=active.mean(0).tolist(),
            active_minus_static_three=paired(active[:, -1] - static[:, -1], groups),
            active_two_minus_static_three=paired(active[:, 1] - static[:, -1], groups),
        )
    (doc / "static-check.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(doc / "static-check-scores.npz", **raw)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--run", type=Path, default=RUN)
    c.add_argument("--doc", type=Path, default=DOC)
    c.add_argument("--artifacts", type=Path, default=ART)
    c.add_argument("--old", type=Path, default=Path("runs/cross-current"))
    c.add_argument("--inventory", type=Path, default=Path("runs/frontier"))
    a = c.parse_args()
    torch.set_num_threads(1)
    run(a.run, a.artifacts, a.doc, a.old, a.inventory)
