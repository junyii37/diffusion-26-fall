"""Frozen posterior sample budgets and stimulus grid. See the supplement protocol."""

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from numba import set_num_threads
from scipy.special import ndtr, ndtri

from .active_data import ART as ACTIVE
from .active_data import parameters
from .active_transfer import spline
from .conditional_bench import Mixture
from .models import EndpointStudent
from .response_transfer import ART, DURATION, context, fire, response
from .spectral_design import spectral
from .spectral_fit import load_diffusion, load_encoder
from .waveform_eval import sample_student

DOC = Path("docs/sampling-supplement")
METHODS = ("diffusion", "scratch", "point-residual", "mdn", "flow", "point")
BUDGETS = (8, 16, 32, 64, 128)
AMPS = np.array([135, 270, 405, 540, 810, 1080, 1620, 2430], dtype=float)
WIDTHS = np.array([1, 2, 5, 10, 20], dtype=float)
CURRENT_GRID = np.tile(AMPS, len(WIDTHS))
DURATION_GRID = np.repeat(WIDTHS, len(AMPS))


class Frozen:
    def __init__(self):
        self.encoder = load_encoder().eval()
        self.diffusion = load_diffusion()
        weights = torch.load("artifacts/claim-check/student-71.pt", weights_only=True)
        self.scratch = EndpointStudent(weights["x"], 6)
        self.scratch.load_state_dict(weights["scratch"])
        self.scratch.eval()
        weights = torch.load(ART / "mdn.pt", weights_only=True)
        self.mdn = Mixture(weights["x"], 6)
        self.mdn.load_state_dict(weights["state"])
        self.mdn.eval()
        weights = torch.load(ART / "flow.pt", weights_only=True)
        self.flow = spline(weights["x"].numpy(), weights["u"].numpy())
        self.flow.load_state_dict(weights["state"])
        self.flow.eval()
        cfg = torch.load(ART / "protocol.pt", weights_only=True)
        self.residuals = cfg["resid"].numpy()
        self.currents = np.asarray(cfg["currents"], dtype=float)
        self.order = torch.tensor(
            torch.load(ACTIVE / "spectral-policy.pt", weights_only=True)["fixed"][:3]
        )

    def draws(self, method, x, n, rng, seed):
        if method in ("diffusion", "scratch"):
            net = self.diffusion if method == "diffusion" else self.scratch
            noise = rng.standard_normal((len(x), n, 6)).astype(np.float32)
            return sample_student(net, x.numpy(), noise)[:, :, :5]
        if method == "mdn":
            return self.mdn.draws(x, n, seed)[:, :, :5]
        if method == "flow":
            parts = [
                self.flow.sample((n,), condition=chunk).transpose(0, 1) for chunk in x.split(64)
            ]
            return torch.special.ndtr(torch.cat(parts).double()).numpy()[:, :, :5]
        point = self.encoder.direct(x).sigmoid().numpy()[:, None, 1:]
        if method == "point":
            return point
        ids = rng.integers(len(self.residuals), size=(len(x), n))
        return ndtr(ndtri(point.clip(1e-7, 1 - 1e-7)) + self.residuals[ids])


def grid_events(units):
    bank = parameters(np.asarray(units, dtype=float).reshape(-1, 5))
    return fire(bank, CURRENT_GRID, DURATION_GRID).reshape(*units.shape[:-1], -1)


@torch.inference_mode()
def evaluate(split, threads):
    set_num_threads(threads)
    model = Frozen()
    data = spectral("spectral-" + split)
    x = context(model.encoder, data)
    seed = {"test": 675793, "repeat": 675797}[split]
    grid_seed = {"test": 15431, "repeat": 15432}[split]
    ids = np.sort(np.random.default_rng(grid_seed).choice(len(x), 512, replace=False))
    units = data["unit"][:, :5]
    truth = response(units, model.currents)
    grid_truth = grid_events(units[ids])
    overlap = [
        np.flatnonzero((CURRENT_GRID == c) & (DURATION_GRID == d))[0]
        for c, d in zip(model.currents, DURATION, strict=True)
    ]
    np.testing.assert_array_equal(grid_truth[:, overlap], truth[ids])
    out = {"truth": truth, "grid_truth": grid_truth, "grid_ids": ids}
    for name in METHODS:
        torch.manual_seed(seed)
        bank = model.draws(name, x, 128, np.random.default_rng(seed), seed)
        y = response(bank, model.currents)
        n = y.shape[1]
        counts = y.reshape(len(x), -1, min(n, 8), 3).sum(2).astype(np.uint8)
        grid = grid_events(bank[ids, :64]).sum(1).astype(np.uint8)
        np.testing.assert_array_equal(grid[:, overlap], y[ids, :64].sum(1))
        if name in ("point", "diffusion"):
            with np.load(f"docs/response-transfer/{split}.npz") as original:
                np.testing.assert_array_equal(truth, original["truth"])
                np.testing.assert_array_equal(y[:, :64].mean(1), original[name])
        out["counts/" + name] = counts
        out["grid/" + name] = grid
        print(split, name, flush=True)
    np.savez_compressed(DOC / f"{split}.npz", **out)


@torch.inference_mode()
def timing():
    set_num_threads(1)
    model = Frozen()
    features = spectral("valid")["f"]
    order = model.order
    mask = torch.zeros(1, 9, dtype=torch.bool)
    mask[:, order] = True
    rng = np.random.default_rng(41217)
    torch.manual_seed(6401)
    ids = rng.choice(len(features), size=148, replace=False)
    configs = [(m, k) for m in METHODS for k in ((1,) if m == "point" else BUDGETS)]
    samples = {f"{m}/{k}": [] for m, k in configs}
    for j, i in enumerate(ids):
        for ix in rng.permutation(len(configs)):
            name, n = configs[ix]
            tic = perf_counter_ns()
            e = torch.zeros(1, 9, 64)
            e[:, order] = model.encoder.embed(torch.from_numpy(features[i : i + 1, order]), order)
            x = model.encoder.aggregate(e, mask)
            bank = model.draws(name, x, n, rng, 90071 + j)
            mid = perf_counter_ns()
            p = response(bank, model.currents).mean(1)
            end = perf_counter_ns()
            assert p.shape == (1, 3) and np.isfinite(p).all()
            if j >= 20:
                samples[f"{name}/{n}"].append([(mid - tic) / 1e6, (end - tic) / 1e6])
    np.savez_compressed(
        DOC / "timing.npz",
        **samples,
        ids=ids[20:],
        torch_version=str(torch.__version__),
        python=platform.python_version(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("timing", "test", "repeat"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "timing":
        timing()
    else:
        evaluate(args.stage, args.threads)
