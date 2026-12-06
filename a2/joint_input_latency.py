"""CPU time from one precomputed voltage summary to 128 physically scaled joint draws."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .joint_input_data import ART, DOC, RUN, physical
from .joint_input_eval import DRAWS, bank, student_draws
from .joint_input_fit import SEEDS, load
from .models import transport


@torch.inference_mode()
def timed_samples(name, nets, x):
    if name == "one-step":
        unit = student_draws(nets[name], x, torch.randn(1, DRAWS, 7))[0]
    elif name == "teacher":
        z = transport(nets[name], torch.randn(DRAWS, 7), x.expand(DRAWS, -1), 32)
        unit = torch.special.ndtr(z.double()).numpy()
    else:
        z = nets[name].sample((DRAWS,), condition=x)
        unit = torch.special.ndtr(z.double()).numpy()[:, 0, :]
    return physical(unit)


def measure(root, art, doc):
    torch.set_num_threads(1)
    x = torch.from_numpy(bank(root / "test.npz")["full"][:128])
    names = ["one-step", "flow", "teacher"]
    times = {k: [] for k in names}
    for seed in SEEDS:
        nets = load(art, seed)
        torch.manual_seed(883)
        order = np.random.default_rng(963)
        for i in range(12 + len(x)):
            context = x[i % len(x) : i % len(x) + 1]
            for k in order.permutation(names):
                start = perf_counter_ns()
                result = timed_samples(k, nets, context)
                elapsed_ms = (perf_counter_ns() - start) * 1e-6
                if result.shape != (DRAWS, 7):
                    raise ValueError("Wrong shape in latency benchmark")
                if i >= 12:
                    times[k].append(elapsed_ms)
    info = {
        "unit": "ms per observation, 128 draws",
        "cpu_threads": 1,
        "warmups_per_seed": 12,
        "training_seeds": list(SEEDS),
        "per_method_measurements": len(x) * len(SEEDS),
        "median_ms": {k: float(np.median(v)) for k, v in times.items()},
        "p90_ms": {k: float(np.percentile(v, 90)) for k, v in times.items()},
    }
    doc.mkdir(parents=True, exist_ok=True)
    (doc / "latency.json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez_compressed(doc / "latency-samples.npz", **times)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--artifacts", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    args = cli.parse_args()
    measure(args.run, args.artifacts, args.doc)
