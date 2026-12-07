"""Sequential current selection. The controller has no access to unqueried outcomes."""

import argparse
from functools import lru_cache
from itertools import combinations
import json

import numpy as np
import torch
from scipy.special import ndtr, xlogy

from .closed_loop_fit import ART, context, group_split, load
from .cross_current_sim import count_spikes
from .frontier_inverse import bank

DRAWS = 128
NOISE = 0.25
BINS = np.arange(0.125, 7.01, 0.25)
METHODS = ("one-step", "flow", "bank")
POLICIES = ("fixed", "threshold", "eig", "risk")


def interp_plan(grid, target):
    if len(grid) == 1:
        i = np.zeros(len(target), dtype=int)
        return i, i, np.zeros(len(target))
    hi = np.searchsorted(grid, target).clip(1, len(grid) - 1)
    lo = hi - 1
    w = ((target - grid[lo]) / (grid[hi] - grid[lo])).clip(0, 1)
    return lo, hi, w


def interpolate(grid, rows, target):
    lo, hi, w = interp_plan(grid, target)
    return rows[..., lo] + w * (rows[..., hi] - rows[..., lo])


def layout_choice(x, pool, fraction):
    target = x[pool[0]] + fraction * (x[pool[-1]] - x[pool[0]])
    return int(pool[np.argmin(abs(x[pool] - target))])


def heuristic(policy, x, pool, seen, y):
    avail = np.setdiff1d(pool, seen)
    if policy == "fixed":
        if len(seen) == 1:
            return int(avail[-1])
        target = (x[pool[0]] + x[pool[-1]]) / 2
    else:
        if np.all(y == 0) and pool[-1] in avail:
            return int(pool[-1])
        if np.all(y > 0) and pool[0] in avail:
            return int(pool[0])
        if (y == 0).any() and (y > 0).any():
            low = x[seen[y == 0]].max()
            high = x[seen[y > 0]].min()
            bracket = avail[(x[avail] > low) & (x[avail] < high)]
            if len(bracket):
                return int(bracket[np.argmin(abs(x[bracket] - (low + high) / 2))])
        # Once the threshold is bracketed at adjacent levels, fill the widest uncovered region.
        return int(avail[np.argmax(abs(x[avail, None] - x[seen][None, :]).min(1))])
    return int(avail[np.argmin(abs(x[avail] - target))])


def information(curves):
    """Finite-particle MI for quantized, noisy log-counts at each candidate."""
    cdf = ndtr((BINS - np.log1p(curves)[:, :, None]) / NOISE)
    p = np.diff(cdf, axis=-1, prepend=0.0, append=1.0)
    mixed = p.mean(0)
    return (-xlogy(mixed, mixed).sum(-1)) - (-xlogy(p, p).sum(-1)).mean(0)


@lru_cache(maxsize=1)
def categorical_table():
    grid = np.arange(10001) / 1000
    cdf = ndtr((BINS - grid[:, None]) / NOISE)
    p = np.diff(cdf, axis=-1, prepend=0.0, append=1.0)
    return p, -xlogy(p, p).sum(-1)


def fast_information(curves):
    pos = np.log1p(curves) * 1000
    if pos.max() >= 10000:
        return information(curves)
    k = pos.astype(int)
    frac = pos - k
    probs, entropy = categorical_table()
    mixed = (probs[k] + frac[:, :, None] * (probs[k + 1] - probs[k])).mean(0)
    conditional = (entropy[k] + frac * (entropy[k + 1] - entropy[k])).mean(0)
    return -xlogy(mixed, mixed).sum(-1) - conditional


def plan_two(x, pool, targets, profiles, first):
    """Choose the final pair jointly, then order it by expected two-shot error."""

    def loss(ids):
        s = np.sort(ids)
        pred = interpolate(x[s], profiles[:, s], x[targets])
        return np.abs(profiles[:, targets] - pred).mean()

    pair = min(combinations([i for i in pool if i != first], 2), key=lambda v: loss([first, *v]))
    return [first, *sorted(pair, key=lambda j: loss([first, j]))]


def conditional_curves(x, curves, seen, y):
    return np.maximum(curves + interpolate(x[seen], y - curves[:, seen], x), 0.0)


def expected_error(x, curves, seen, y, avail, targets):
    # Score a hypothetical measurement separately under each posterior draw.
    plausible = conditional_curves(x, curves, seen, y)
    score = []
    for j in avail:
        ids = np.sort(np.append(seen, j))
        vals = plausible[:, ids].copy()
        vals[:, np.searchsorted(ids, seen)] = y
        predicted = interpolate(x[ids], vals, x[targets])
        score.append(np.abs(predicted - plausible[:, targets]).mean())
    return np.array(score)


class Controller:
    def __init__(self, art, seed):
        self.nets = load(art, seed)
        curves, unit = bank()
        tr, _ = group_split(len(unit))
        self.unit, self.curves = unit[tr], curves[tr]
        self.grid = np.linspace(0, 1, curves.shape[1])

    @torch.inference_mode()
    def posterior(self, method, x, seen, y, seed):
        if method == "bank":
            obs = interpolate(self.grid, self.curves, x[seen])
            ll = -0.5 * np.square((np.log1p(obs) - np.log1p(y)) / NOISE).sum(1)
            weights = np.exp(ll - ll.max())
            ids = np.random.default_rng(seed).choice(len(ll), DRAWS, p=weights / weights.sum())
            return self.unit[ids], interpolate(self.grid, self.curves[ids], x)
        c = context(x[seen], y)
        if method == "one-step":
            g = torch.Generator().manual_seed(seed)
            latent = self.nets[method](torch.randn(DRAWS, 9, generator=g), c)
        elif method == "flow":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                latent = self.nets[method].sample((DRAWS,), condition=c)[:, 0, :]
        else:
            raise ValueError(method)
        unit = torch.special.ndtr(latent)
        values = self.nets["forward"](unit * 2 - 1).clamp_min(0).square().numpy()
        return unit.numpy(), interpolate(self.grid, values, x)

    def choose(self, policy, x, pool, targets, seen, y, curves):
        if policy in ("fixed", "threshold"):
            return heuristic(policy, x, pool, seen, y)
        avail = np.setdiff1d(pool, seen)
        if policy in ("eig", "eig-fast"):
            utility = information if policy == "eig" else fast_information
            return int(avail[np.argmax(utility(curves[:, avail]))])
        if policy == "horizon":
            if len(seen) == 1:
                profile = conditional_curves(x, curves, seen, y)
                return int(plan_two(x, pool, targets, profile, seen[0])[1])
            policy = "risk"
        if policy == "risk":
            return int(avail[np.argmin(expected_error(x, curves, seen, y, avail, targets))])
        raise ValueError(policy)


def suggest(amps, history, targets, controller, method="one-step", policy="eig", seed=1301):
    """Online entry point. Amplitudes in pA, history maps applied amplitudes to counts."""
    amps = np.asarray(amps, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if (
        len(amps) < 3
        or not np.isfinite(amps).all()
        or not np.all(np.diff(amps) > 0)
        or amps[0] <= 0
    ):
        raise ValueError("Supply at least three distinct, positive, ordered candidate currents")
    if (
        not len(targets)
        or not np.isfinite(targets).all()
        or targets.min() < amps.min()
        or targets.max() > amps.max()
    ):
        raise ValueError("Prediction targets must be within the candidate range")
    if len(history) > 2 or any(
        a not in amps or not np.isfinite(y) or y < 0 for a, y in history.items()
    ):
        raise ValueError("Supply zero, one or two observed candidate currents with counts")
    full = np.union1d(amps, targets)
    x = full / full[-1]
    pool = np.searchsorted(full, amps)
    if not history:
        return float(full[layout_choice(x, pool, 0.25)])
    keys = sorted(history)
    seen = np.searchsorted(full, keys)
    y = np.array([history[a] for a in keys])
    curves = None
    if policy in ("risk", "eig", "eig-fast", "horizon"):
        _, curves = controller.posterior(method, x, seen, y, seed)
    j = controller.choose(policy, x, pool, np.searchsorted(full, targets), seen, y, curves)
    return float(full[j])


def next_after_trace(
    amps,
    past_counts,
    last_amp,
    waveform_mV,
    dt_ms,
    targets,
    controller,
    method="one-step",
    policy="eig",
    seed=1301,
):
    """Complete compute path from buffered step recording to the next pA command."""
    if not np.isfinite(dt_ms) or dt_ms <= 0 or last_amp in past_counts:
        raise ValueError("Expected a new current and positive sample spacing")
    wave = np.asarray(waveform_mV, dtype=float)
    if wave.ndim != 1 or len(wave) < 2 or not np.isfinite(wave).all():
        raise ValueError("Invalid voltage recording")
    history = dict(past_counts)
    history[last_amp] = int(count_spikes(wave, dt_ms))
    return suggest(amps, history, targets, controller, method, policy, seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--amps", required=True, type=json.loads)
    cli.add_argument("--history", default={}, type=json.loads)
    cli.add_argument("--targets", type=json.loads)
    cli.add_argument("--method", choices=METHODS, default="one-step")
    cli.add_argument("--policy", choices=(*POLICIES, "eig-fast", "horizon"), default="eig")
    a = cli.parse_args()
    torch.set_num_threads(1)
    result = suggest(
        a.amps,
        {float(k): v for k, v in a.history.items()},
        a.targets or a.amps,
        Controller(ART, 71),
        a.method,
        a.policy,
    )
    print(json.dumps({"next_pA": result}))
