"""Interleaved timings on buffered synthetic voltage traces. Excludes acquisition and device I/O."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from . import hh
from .closed_loop import Controller, layout_choice, next_after_trace
from .closed_loop_data import split_currents
from .closed_loop_fit import ART, DOC, RUN, SEEDS
from .cross_current_sim import LOW9, HIGH9, DT, count_spikes


def measure(run, art, doc):
    with np.load(run / "fresh.npz") as z:
        amp = z["amps"] * 360
        q, h = split_currents(amp)
        levels = [layout_choice(amp, q, 0.25), q[-1]]
        waveforms = []
        for i in range(64):
            theta = LOW9 + (HIGH9 - LOW9) * z["units"][i]
            w = []
            for j in levels:
                drive = np.zeros(round(1500 / DT) + 1)
                drive[round(270 / DT) : round(1270 / DT)] = amp[j] / 360 * np.exp(theta[-1])
                v = hh.simulate(theta[:8], int(z["seeds"][i, j]), drive, DT)
                count = int(count_spikes(v, DT))
                if count != z["counts"][i, j]:
                    raise ValueError("Buffered replay mismatch")
                w.append((v, count))
            waveforms.append(w)
    tags = [
        "one-step/eig-fast",
        "one-step/horizon",
        "one-step/eig",
        "one-step/risk",
        "flow/eig",
        "flow/risk",
        "bank/eig",
        "bank/risk",
        "one-step/fixed",
        "one-step/threshold",
    ]
    times = {k: [] for k in tags}
    for seed in SEEDS:
        ctrl = Controller(art, seed)
        rng = np.random.default_rng(65122)
        for counter in range(8 + len(waveforms)):
            i = counter % len(waveforms)
            for stage in (0, 1):
                v, _ = waveforms[i][stage]
                previous = {} if stage == 0 else {amp[levels[0]]: waveforms[i][0][1]}
                for tag in rng.permutation(tags):
                    method, policy = tag.split("/")
                    t = perf_counter_ns()
                    nxt = next_after_trace(
                        amp[q],
                        previous,
                        amp[levels[stage]],
                        v,
                        DT,
                        amp[h],
                        ctrl,
                        method,
                        policy,
                        5000 + i,
                    )
                    elapsed = (perf_counter_ns() - t) * 1e-6
                    if nxt not in amp[q]:
                        raise ValueError("Invalid current")
                    if counter >= 8:
                        times[tag].append(elapsed)
    report = {
        k: {
            "n": len(v),
            "median_ms": float(np.median(v)),
            "p95_ms": float(np.quantile(v, 0.95)),
            "fraction_under_one_ms": float(np.mean(np.array(v) <= 1)),
        }
        for k, v in times.items()
    }
    (doc / "latency.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(doc / "latency-samples.npz", **times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--artifacts", type=Path, default=ART)
    p.add_argument("--doc", type=Path, default=DOC)
    a = p.parse_args()
    torch.set_num_threads(1)
    measure(a.run, a.artifacts, a.doc)
