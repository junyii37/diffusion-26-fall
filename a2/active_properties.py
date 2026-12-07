"""Matched feature ablations, slow potassium intervention and physical-unit posterior diagnostics."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .active_data import ART, DOC, RUN, read, trials, view
from .active_fit import load_student
from .active_observer import FULL, classifiers, posterior_stats
from .closed_loop_report import paired
from .waveform_eval import sample_student
from .waveform_fit import context


def intervention(job):
    return trials(*job, interventions=True)


def evaluate(split, art=ART, run=RUN, doc=DOC):
    d = read(run, split)
    u = d["unit"][:, :5]
    noise = np.random.default_rng(915271).standard_normal((len(u), 128, 5)).astype(np.float32)
    rng = np.random.default_rng(3687)
    mask = d["features"][:, 0, 2] + d["features"][:, 0, 22] > 0
    _, mdn = classifiers(art, FULL)
    fit = {k: load_student(art, k) for k in ("timing", "waveform", "phase", FULL)}
    fit["scratch"] = load_student(art, FULL, "scratch")
    ref = rng.random(noise.shape)
    out, archive = {}, {}
    for idx, title in ((-1, "first"), (4, "high-positive")):
        stats = {}
        for k in ("prior", *fit, "MDN5"):
            if k == "prior":
                samples = ref
            else:
                x = context(view(d, k if k in ("timing", "waveform", "phase") else FULL), idx)
                samples = (
                    mdn.draws(x, 128, 75377) if k == "MDN5" else sample_student(fit[k], x, noise)
                )
            stats[k] = posterior_stats(samples, u)
        means = {
            k: {m: v[m].mean(0).tolist() for m in ("energy", "ae", "cover", "width")}
            for k, v in stats.items()
        }
        pairs = {}
        for a, b in (
            ("phase", "waveform"),
            ("waveform", "timing"),
            (FULL, "phase"),
            (FULL, "MDN5"),
            (FULL, "scratch"),
            (FULL, "prior"),
        ):
            pairs[a + "-" + b] = {
                g: paired((stats[a]["energy"] - stats[b]["energy"])[ix])
                for g, ix in (
                    ("all", np.ones(len(u), bool)),
                    ("first_silent", ~mask),
                    ("first_spiked", mask),
                )
                if ix.any()
            }
        out[title] = {"means": means, "paired_energy": pairs, "first_spiked": int(mask.sum())}
        archive.update(
            {
                f"{title}/{k}/{m}": s[m]
                for k, s in stats.items()
                for m in ("energy", "ae", "cover", "width")
            }
        )
    with ProcessPoolExecutor(2) as pool:
        items = list(
            pool.map(
                intervention,
                zip(d["unit"][:256], d["label"][:256], d["seeds"][:256], strict=True),
                chunksize=8,
            )
        )
    vm, c, adapt = (np.array(v) for v in zip(*items, strict=True))
    out["paired_M_intervention"] = {
        "n": len(vm),
        "mean_abs_voltage_change_mV": paired(vm),
        "high_minus_low_spikes": paired(c[:, 1] - c[:, 0]),
        "high_minus_low_change_in_counts": paired(adapt[:, 1] - adapt[:, 0]),
    }
    (doc / f"properties-{split}.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(
        doc / f"properties-{split}-scores.npz",
        **archive,
        voltage_change=vm,
        intervention_counts=c,
        intervention_adaptation=adapt,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for s in ("test", "repeat"):
        evaluate(s)
