"""Frozen cross-source forecasts on UHN human patch-clamp recordings."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from scipy.signal import find_peaks

from . import hh
from .cross_current_data import cohort, split
from .cross_current_fit import SEEDS
from .cross_current_guidance import one, rank_candidates
from .cross_current_predict import linear, power
from .cross_current_score import write_json
from .cross_current_sim import DT, GRID, HIGH9, LOW9

REV = "3f9f262319ddfcd8d52e242f5351b95ce89278c9"
URL = f"https://raw.githubusercontent.com/magland/neurosift-ndrh-2026-presentation/{REV}/exploration2/cell_features.json"
DIGEST = "3caec7707879c323974d9a64b4506164f18be955cd45bda22b0063677be52c2d"
DEST = Path("docs/cross-current/human")


def records(root):
    path = root / "human-features.json"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected human source digest")
    if not path.exists():
        path.write_bytes(data)
    cells = []
    for r in json.loads(data):
        if r["dandiset_id"] != "000293" or r.get("species") != "human":
            continue
        assert r["version"] == "0.220708.1652"
        dur = r.get("step_dur_s")
        if dur is None or not 0.5 <= dur <= 1.5:
            continue
        counts = defaultdict(list)
        for row in r["fi"]:
            amp = round(row["amp_pA"] / 5) * 5
            if amp > 0:
                count = row["n_spikes"]
                assert isinstance(count, int) and count >= 0
                counts[amp].append(count)
        amps = np.array(sorted(counts))
        if len(amps) < 6:
            continue
        cal, held = split(len(amps))
        observed = np.array([np.median(counts[a]) for a in amps])
        ap = r.get("ap")
        latency = None
        level = None
        if ap and r.get("rheobase_pA") is not None:
            level = round(r["rheobase_pA"] / 5) * 5
            latency = 1000 * (ap["peak_idx"] / r["rate"] - r["step_onset_s"])
        cells.append(
            {
                "asset": r["asset_id"],
                "group": r["subject_id"].split("-")[0],
                "record": r["subject_id"],
                "duration": dur,
                "x": amps,
                "count": observed,
                "cal": cal,
                "held": held,
                "peak_ms": latency,
                "rheobase": level,
            }
        )
    if len({c["asset"] for c in cells}) != len(cells):
        raise ValueError("Repeated asset")
    return sorted(cells, key=lambda c: c["asset"])


def forecast(job):
    root, asset, x, cal, y, donors, seed, path = job
    key = str(int(asset.replace("-", "")[:15], 16))
    args = root, key, x, cal, y, donors, seed
    result = one(args)
    pred = result["predictions"]
    params = result["unit_parameters"]
    # Same screening noise and fresh replays as diffusion; separate RNG for ABC selection.
    rng = np.random.default_rng([int(key), seed, 22914])
    rng.integers(2**31)
    choice_rng = np.random.default_rng([int(key), seed, 331])
    with np.load(root / "bank.npz") as bank:
        curves, points = bank["curves"], bank["params"]
    anchor = x[cal]
    interp = np.stack([np.interp(anchor, GRID, v) for v in curves])
    ids = np.argsort(np.abs(interp - y).mean(1), kind="stable")[:64]
    candidates = points[choice_rng.choice(ids, 48, replace=False)]
    abc, chosen = rank_candidates(candidates, x, cal, y, np.array(pred["donor"]), rng)
    for old, new in (("donor-guided", "ABC-guided"), ("counts-only", "ABC-counts")):
        pred[new] = abc[old]
        params[new] = chosen[old]
    pred["linear"] = linear(x, anchor, y).tolist()
    pred["power"] = power(x, anchor, y).tolist()
    write_json(
        path,
        {
            "asset": asset,
            "seed": seed,
            "predictions": pred,
            "unit_parameters": params,
            "input_x": x.tolist(),
            "observed": y.tolist(),
            "anchor_index": cal.tolist(),
        },
    )


def peak_delay(unit, level, seed):
    theta = LOW9 + (HIGH9 - LOW9) * np.asarray(unit)
    on, off = round(270 / DT), round(1270 / DT)
    current = np.zeros(round(1500 / DT) + 1)
    current[on:off] = level * np.exp(theta[-1])
    v = hh.simulate(theta[:8], seed, current, DT, initial_voltage=-70.0)
    peaks, _ = find_peaks(v[on:off], height=0, prominence=20, distance=int(1 / DT))
    if len(peaks) and peaks[0] * DT < 500:
        return float(peaks[0] * DT)
    return None


def run(root, workers):
    folder = root / "human-forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    donors = [(c["cell"], c["x"] / c["x"][-1], c["y"]) for c in cohort(root) if c["dev"]]
    jobs = []
    for c in records(root):
        x, cal = c["x"], c["cal"]
        # All matched-duration records in this source have exactly one-second steps.
        if abs(c["duration"] - 1) <= 0.01 and c["duration"] != 1:
            raise ValueError("Run separate count and rate arms for near-one-second steps")
        for seed in SEEDS:
            path = folder / f"{c['asset']}-{seed}.json"
            jobs.append(
                (
                    root,
                    c["asset"],
                    x / x[-1],
                    cal,
                    c["count"][cal] / c["duration"],
                    donors,
                    seed,
                    path,
                )
            )
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(forecast, jobs):
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.run, args.workers)
