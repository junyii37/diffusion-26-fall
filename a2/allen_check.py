"""Prior predictive check on one archived Allen current-clamp sweep."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle
from urllib.request import urlopen

import numpy as np

from . import hh

ARCHIVE = ("https://raw.githubusercontent.com/mackelab/IdentifyMechanisticModels_2020/"
           "b93c90ec6156ae5f8afee6aaac7317373e9caf5e/6_allen/support_files/"
           "ephys_cell_518290966_sweep_number_57.pkl")
SHA256 = "bfbee25287f1b90c3156c7970ecbd304a7babc735adfcea4d6a77d9126f460e0"
# Cell-specific settings in the paper's 6_allen/01_model_fitting.ipynb.
AREA_CM2 = 0.0234 / 126
JUNCTION_MV = -14.0


def decode_sweep(raw, digest):
    # Only deserialize the exact, pinned, numeric archive checked against upstream Git.
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Allen sweep content differs from the pinned archive")
    voltage, current, dt, t_on, t_last = pickle.loads(raw, encoding="latin1")
    voltage = voltage.ravel().astype(float) + JUNCTION_MV
    current = current.ravel().astype(float)  # µA
    active = np.flatnonzero(current != 0)
    on, off = int(active[0]), int(active[-1] + 1)
    if (len(active) != off - on or len(voltage) != len(current)
            or not np.allclose([on * dt, (off - 1) * dt], [t_on, t_last])):
        raise ValueError("Current trace does not match the archived square pulse")
    return voltage, current, float(dt), on, off


def load_sweep():
    with urlopen(ARCHIVE, timeout=30) as response:
        return decode_sweep(response.read(), SHA256)


def check(path, seed=1801, size=512):
    voltage, current, dt, on, off = load_sweep()
    observed = hh.summarize(voltage, on, off, dt)
    rng = np.random.default_rng(seed)
    parameters = rng.uniform(hh.LOW, hh.HIGH, size=(size, 2))
    noise = rng.integers(0, 2**32, size=size, dtype=np.uint32)
    density = current / AREA_CM2
    predictions = np.stack([hh.summarize(hh.simulate(p, s, density, dt, voltage[0]), on, off, dt)
                            for p, s in zip(parameters, noise)])
    lower, upper = np.quantile(predictions, [0.025, 0.975], axis=0)
    features = {name: dict(observed=float(value), prior95=[float(lo), float(hi)],
                           simulated_range=[float(column.min()), float(column.max())])
                for name, value, lo, hi, column in zip(hh.FEATURES, observed, lower, upper, predictions.T)}
    result = dict(specimen=518290966, sweep=57, archive=ARCHIVE, sha256=SHA256, seed=seed,
                  simulations=size, dt_ms=float(dt), stimulus_ms=[float(on*dt), float(off*dt)],
                  current_pA=float(np.median(current[on:off])*1e6), assumed_area_cm2=AREA_CM2,
                  junction_correction_mV=JUNCTION_MV, initial_voltage_mV=float(voltage[0]),
                  features=features)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/replication/allen.json"))
    args = parser.parse_args()
    check(args.output)
