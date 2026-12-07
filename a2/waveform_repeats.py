"""Test whether cell-specific waveforms selected with privileged information transfer to new trials."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .closed_loop_report import paired
from .waveform_data import ACTIONS, ART, DOC, RUN, record_cell
from .waveform_eval import predictions, sample_student
from .waveform_fit import context, load_student


def fresh_scores(data, net, seed, workers):
    rng = np.random.default_rng(seed)
    seeds = rng.integers(2**32, size=len(data["unit"]))
    jobs = zip(data["unit"], data["label"], seeds, strict=True)
    with ProcessPoolExecutor(workers) as pool:
        features = np.stack(list(pool.map(record_cell, jobs, chunksize=8)))
    # All policies condition on exactly the original first observation.
    features[:, 0] = data["features"][:, 0]
    truth = data["unit"][:, :3].astype(np.float32)
    noise = rng.standard_normal((len(features), 128, 3)).astype(np.float32)
    scores = []
    for action in range(len(ACTIONS)):
        samples = sample_student(net, context(features, action), noise)
        scores.append(predictions(samples, truth)[:, 0])
    return np.stack(scores, axis=1)


def across_trials(original, selection_repeat, scoring_repeat, static, adaptive):
    choice = ((original + selection_repeat) / 2).argmin(1)
    indices = np.arange(len(choice))
    fixed_score = scoring_repeat[indices, static]
    selected = scoring_repeat[indices, choice]
    online = scoring_repeat[indices, adaptive]
    return choice, {
        "fixed": fixed_score.mean(),
        "prior_trials": selected.mean(),
        "adaptive": online.mean(),
        "prior_trials_minus_fixed": paired(selected - fixed_score),
        "adaptive_minus_fixed": paired(online - fixed_score),
        "choice_frequencies": np.bincount(choice, minlength=len(ACTIONS)).tolist(),
    }


def run(root, art, doc, workers):
    torch.set_num_threads(1)
    net = load_student(art)
    results = {}
    archive = {}
    for split, seed in [("test", 184621), ("repeat", 184837)]:
        with np.load(doc / f"{split}-scores.npz") as z:
            original = z["diffusion"][:, 1:, 0]
            static, adaptive = z["diffusion_fixed"], z["diffusion_adaptive"]
        with np.load(root / f"{split}.npz") as z:
            data = dict(z)
        r1 = fresh_scores(data, net, seed, workers)
        r2 = fresh_scores(data, net, seed + 1, workers)
        choice, results[split] = across_trials(original, r1, r2, static, adaptive)
        archive.update({f"{split}_development": r1, f"{split}_held": r2, f"{split}_choice": choice})
        print(split, results[split]["prior_trials_minus_fixed"], flush=True)
    np.savez_compressed(doc / "repeat-trials-scores.npz", **archive)
    (doc / "repeat-trials.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--art", type=Path, default=ART)
    parser.add_argument("--doc", type=Path, default=DOC)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.run, args.art, args.doc, args.workers)
