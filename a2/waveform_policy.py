"""Choose the next two-window waveform from a complete 530-ms first voltage trace."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .closed_loop_synapse import trace_features
from .joint_input_data import physical
from .waveform_data import ACTIONS, ART, CURRENTS, DOC, RUN, measure_voltage
from .waveform_eval import expected_losses

OBJECTIVES = ("joint", "diffusion", "mechanism", "neighbors")


def load_policy(art, objective):
    with np.load(art / f"{objective}-policy.npz") as z:
        return dict(z)


def next_waveform(policy, voltage_mV):
    loss = expected_losses(policy, trace_features(voltage_mV))
    return ACTIONS[loss[0].argmin()].copy()


def benchmark(root, art, doc):
    with np.load(root / "test.npz") as z:
        trials = []
        for idx in range(48):
            rng = np.random.default_rng(z["seeds"][idx])
            v = measure_voltage(physical(z["unit"][idx]), z["label"][idx], CURRENTS[0], rng)
            np.testing.assert_array_equal(
                trace_features(v).astype(np.float32), z["features"][idx, 0]
            )
            trials.append(v)
    policy = load_policy(art, "joint")
    for v in trials:
        next_waveform(policy, v)
    samples = []
    for i in np.tile(np.arange(len(trials)), 8):
        start = perf_counter_ns()
        next_waveform(policy, trials[i])
        samples.append((perf_counter_ns() - start) / 1e6)
    doc.mkdir(exist_ok=True, parents=True)
    summary = {
        "n": len(samples),
        "n_traces": len(trials),
        "ms_median": np.median(samples),
        "ms_p95": np.quantile(samples, 0.95),
        "under_one_ms": np.mean(np.array(samples) < 1),
        "platform": platform.machine(),
        "numpy": np.__version__,
    }
    np.save(doc / "first-voltage.npy", trials[0])
    np.save(doc / "latency-ms.npy", samples)
    (doc / "latency.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    use = sub.add_parser("choose")
    use.add_argument("trace", type=Path, help="2,121 voltage samples in mV at 0.25 ms")
    use.add_argument("--objective", choices=OBJECTIVES, default="joint")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--run", type=Path, default=RUN)
    bench.add_argument("--doc", type=Path, default=DOC)
    for parser in (use, bench):
        parser.add_argument("--art", type=Path, default=ART)
    args = cli.parse_args()
    if args.command == "benchmark":
        benchmark(args.run, args.art, args.doc)
    else:
        pair = next_waveform(load_policy(args.art, args.objective), np.load(args.trace))
        print(json.dumps({"levels_uA_cm2": pair.tolist(), "durations_ms": [240, 240]}))
