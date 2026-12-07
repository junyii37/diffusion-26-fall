"""Generate short-pulse forecasts using only three long voltages and query commands."""

import json

import numpy as np
import torch
from numba import njit, prange, set_num_threads

from .active_data import parameters
from .claim_replay import encode
from .cross_wave_data import BOUNDS, DOC
from .response_transfer import DT, predictive_draws, spike


@njit(cache=True, parallel=True)
def replay(bank, amps, widths):
    p = np.empty(len(amps))
    for j in prange(len(amps)):
        hits = 0
        for theta in bank:
            # Last observed sample precedes the 4 ms post-pulse cutoff.
            hits += spike(theta, amps[j], widths[j], 4.0 - DT)
        p[j] = hits / len(bank)
    return p


@torch.inference_mode()
def parameter_banks(voltages):
    enc, x = encode(voltages)
    outcomes = {}
    for k, u, _ in predictive_draws(enc, x, 636157):
        outcomes[k] = u
    prior = np.random.default_rng(713149).uniform(size=(64, 5))
    outcomes["prior"] = np.broadcast_to(prior, (len(x), 64, 5))
    outcomes["swapped-cell"] = np.roll(outcomes["diffusion"], 1, axis=0)
    return outcomes


@torch.inference_mode()
def predict():
    cells = json.loads((DOC / "design.json").read_text())["cells"]
    with np.load(DOC / "observations.npz") as obs:
        voltages = obs["voltage"]
        counts = obs["counts"]
    outcomes = parameter_banks(voltages)
    forecast = {}
    for i, c in enumerate(cells):
        a = np.array([r["amp"] for r in c["anchors"]])
        idx = a.argsort()
        amp = np.array([r["amp"] for r in c["targets"]])
        fam = [r["family"] for r in c["targets"]]
        duration = np.array([BOUNDS[k][1] - BOUNDS[k][0] for k in fam])
        for k, bank in outcomes.items():
            p = parameters(bank[i].astype(float))
            p[:, 4] *= a[0] / 360.0
            forecast[k + "/" + c["cell"]] = replay(p, amp, duration)
        full = counts[i, idx, 2] > 0
        forecast["long-event/" + c["cell"]] = np.interp(amp, a[idx], full)
        early = [np.interp(amp, a[idx], counts[i, idx, j] > 0) for j in (0, 1)]
        forecast["window-event/" + c["cell"]] = np.where(
            duration == 50, early[0], early[1]
        )
        forecast["constant-half/" + c["cell"]] = np.full(len(amp), 0.5)
    np.savez_compressed(DOC / "forecasts.npz", **forecast)
    print(
        len(cells),
        "cells,",
        sum(len(c["targets"]) for c in cells),
        "held queries,",
        len(forecast) // len(cells),
        "methods",
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    set_num_threads(3)
    predict()
