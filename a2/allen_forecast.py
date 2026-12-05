"""Fit the first 500 ms of a real current step and predict the following 500 ms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from sbi.inference import NPSE

from . import hh
from .allen_check import AREA_CM2, SHA256, load_sweep
from .models import builders, to_conductance, to_latent, transport

# Same ordering, signs and independent uniform bounds as the paper's 6_allen/model/utils.py.
NAMES = ["g_Na", "g_K", "g_leak", "g_M", "tau_max", "-V_T", "sigma", "-E_leak"]
LOW = np.array([.5, .0001, .0001, .0001, 50., 40., .0001, 35.])
HIGH = np.array([80., 15., .6, .6, 3000., 90., .15, 100.])
SPLIT_SEED = 4301
TRAIN, VALIDATE = 12288, 256


def early_batch(args):
    theta, seeds, current, dt, initial, onset, midpoint = args
    return np.stack([hh.summarize(hh.simulate(p, s, current, dt, initial), onset, midpoint, dt)
                     for p, s in zip(theta, seeds)])


def get_bank(path, current, dt, initial, onset, midpoint, workers):
    target = path / "early.npz"
    rng = np.random.default_rng(SPLIT_SEED)
    theta = rng.uniform(LOW, HIGH, size=(TRAIN + VALIDATE, len(LOW)))
    if target.exists():
        with np.load(target) as data:
            early = data["early"]
            if not np.array_equal(data["theta"], theta) or early.shape != (len(theta), len(hh.FEATURES)):
                raise ValueError(f"Unexpected simulation bank at {target}")
            return theta, early
    seeds = rng.integers(2**32, size=len(theta))
    # The training simulation stops at the midpoint of the pulse.
    batches = [(p, s, current[:midpoint + 1], dt, initial, onset, midpoint)
               for p, s in zip(np.array_split(theta, workers), np.array_split(seeds, workers))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        early = np.concatenate(list(pool.map(early_batch, batches)))
    if not np.isfinite(early).all():
        raise ValueError("Nonfinite HH summary")
    pending = path / "early.tmp.npz"
    np.savez_compressed(pending, theta=theta, early=early)
    pending.replace(target)
    return theta, early


@torch.no_grad()
def sample(net, obs, n, seed):
    torch.manual_seed(seed)
    x = torch.tensor(obs, dtype=torch.float32).repeat_interleave(n, dim=0)
    draws = [transport(net, torch.randn(len(c), len(LOW)), c, 32) for c in x.split(512)]
    return to_conductance(torch.cat(draws), LOW, HIGH).numpy().reshape(len(obs), n, -1)


def intervals(values):
    return np.quantile(values, [.05, .5, .95], axis=0).T.tolist()


def stimulus_features(v, on, off, dt):
    f = hh.summarize(v, on, off, dt)
    return np.array([f[0], f[3], np.sqrt(f[4])])


def run(path, workers):
    path.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    voltage, current, dt, on, off = load_sweep()
    current = current / AREA_CM2
    mid = on + (off - on) // 2
    theta, x = get_bank(path, current, dt, voltage[0], on, mid, workers)
    x_train, x_val = x[:TRAIN], x[TRAIN:]
    obs = hh.summarize(voltage[:mid + 1], on, mid, dt)
    scale = x_train.std(0).clip(1e-8)
    tree = cKDTree(x_train / scale)
    val_radius = tree.query(x_val / scale, k=32)[0][:, -1]
    real_radius = float(tree.query(obs / scale, k=32)[0][-1])
    closest = tree.query(obs / scale, k=128)[1]
    latent = to_latent(torch.from_numpy(theta[:TRAIN]), LOW, HIGH)
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(len(LOW)), torch.ones(len(LOW))), 1)
    rng = np.random.default_rng(4310)
    # All methods get the identical observed initialization and fresh replay noise.
    proposals = {"prior": rng.uniform(LOW, HIGH, (256, len(LOW))),
                 "ABC-128": theta[rng.choice(closest, 256, replace=True)]}
    calibration = {}
    for fit_seed in (71, 83, 97):
        torch.manual_seed(fit_seed)
        _, builder = builders()
        trainer = NPSE(prior=prior, vf_estimator=builder, show_progress_bars=False)
        trainer.append_simulations(latent, torch.from_numpy(x_train).float())
        net = trainer.train(training_batch_size=128, max_num_epochs=100, stop_after_epochs=20).eval()
        name = f"NPSE-{fit_seed}"
        proposals[name] = sample(net, obs[None], 256, 4320)[0]
        val_samples = sample(net, x_val, 128, 4321)
        lo, hi = np.quantile(val_samples, [.05, .95], axis=1)
        calibration[name] = ((lo <= theta[TRAIN:]) & (theta[TRAIN:] <= hi)).mean(0).tolist()
    replay_seeds = rng.integers(2**32, size=256)
    metrics = {}
    samples = {"replay_seeds": replay_seeds}
    for name, params in proposals.items():
        early, late = [], []
        for p, s in zip(params, replay_seeds):
            v = hh.simulate(p, s, current, dt, voltage[0])
            early.append(stimulus_features(v, on, mid, dt))
            late.append(stimulus_features(v, mid, off, dt))
        late = np.array(late)
        samples.update({f"{name}_params": params, f"{name}_early": np.asarray(early),
                        f"{name}_late": late})
        target = stimulus_features(voltage, mid, off, dt)
        metrics[name] = dict(early=intervals(early), late=intervals(late),
                             late_mae=np.abs(late-target).mean(0).tolist(),
                             theta_quantiles=intervals(params),
                             width_prior_fraction=(np.ptp(np.quantile(params, [.05,.95], axis=0), axis=0)/(HIGH-LOW)).tolist(),
                             sodium_potassium_corr=float(np.corrcoef(params[:, :2].T)[0,1]))
    result = dict(specimen=518290966, sweep=57, archive_sha256=SHA256, seed=SPLIT_SEED,
                  training_pool=TRAIN, synthetic_test=VALIDATE, parameter_order=NAMES,
                  low=LOW.tolist(), high=HIGH.tolist(), posterior_draws=256,
                  fitted_window_ms=[on*dt, mid*dt], held_window_ms=[mid*dt, off*dt],
                  feature_order=["spikes","mean_mV","sd_mV"], quantile_order=[.05,.50,.95],
                  observed_early=stimulus_features(voltage, on, mid, dt).tolist(),
                  observed_late=stimulus_features(voltage, mid, off, dt).tolist(),
                  early_feature_radius32=real_radius, validation_radius_percentile=float(np.mean(val_radius<=real_radius)),
                  simulated_coverage90=calibration, methods=metrics)
    np.savez_compressed(path / "draws.npz", **samples)
    (path / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/allen-forecast"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.run, args.workers)
