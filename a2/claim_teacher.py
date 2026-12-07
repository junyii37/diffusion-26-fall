"""Paired teacher / random initializations on the same three-pulse transfer task."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .active_data import ART as ACTIVE
from .closed_loop_report import paired
from .extended_models import energy_loss, fit_energy
from .frontier_design_fit import fit_conditional
from .models import EndpointStudent, builders, fit_student
from .response_transfer import ART as PROBE
from .response_transfer import context, response
from .spectral_design import spectral
from .spectral_fit import load_diffusion, load_encoder, views
from .waveform_eval import sample_student

ART = Path("artifacts/claim-check")
DOC = Path("docs/claim-check")
SEEDS = (71, 83, 97, 107, 127)
ARMS = ("warm", "scratch", "scratch-long")


def fit(seed):
    enc = load_encoder()
    tx, tz = views(enc, "train", 23623)
    vx, vz = views(enc, "valid", 24205)
    x, z = torch.cat((tx, vx)), torch.cat((tz, vz))
    tr, va = torch.arange(len(tx)), torch.arange(len(tx), len(x))
    tic = perf_counter()
    if seed != 71:
        _, build = builders()
        teacher, _ = fit_conditional(build, x, z, tr, va, seed)
    torch.manual_seed(69437 + seed - 71)
    ti = torch.randperm(len(tx))[:4096]
    vi = torch.randperm(len(vx))[:640]
    with torch.random.fork_rng():
        cold = EndpointStudent(tx[ti], 6)
    if seed == 71:
        warm = load_diffusion()
        reference = torch.load(ACTIVE / "spectral-posterior.pt", weights_only=True)
        we = reference["epochs"][-1]
    else:
        raw, _ = fit_student(teacher, tx[ti], vx[vi], 32, 32)
        warm, we = fit_energy("Energy-warm", raw, x, z, tr, va, seed + 6506)
    warm_time = perf_counter() - tic
    torch.testing.assert_close(cold.center, warm.center)
    torch.testing.assert_close(cold.scale, warm.scale)
    state = {
        "warm": warm.state_dict(),
        "x": tx[:8].clone(),
        "epochs": {"warm": we},
        "seconds": {"warm": None if seed == 71 else warm_time},
    }
    for k, epochs, pat in (("scratch", 80, 15), ("scratch-long", 112, 47)):
        tic = perf_counter()
        model, epoch = fit_energy(
            "Energy-warm",
            cold,
            x,
            z,
            tr,
            va,
            seed + 6506,
            max_epochs=epochs,
            patience=pat,
        )
        state[k] = model.state_dict()
        state["epochs"][k] = epoch
        state["seconds"][k] = perf_counter() - tic
    torch.save(state, ART / f"student-{seed}.pt")
    print(seed, state["epochs"], flush=True)


@torch.inference_mode()
def evaluate():
    enc = load_encoder()
    currents = torch.load(PROBE / "protocol.pt", weights_only=True)["currents"]
    summary = {}
    for split, salt in (("test", 675793), ("repeat", 675797)):
        d = spectral("spectral-" + split)
        x = context(enc, d).numpy()
        noise = (
            np.random.default_rng(salt)
            .standard_normal((len(x), 128, 6))
            .astype("float32")
        )
        u = d["unit"][:, :5]
        truth = response(u, currents)
        results = {}
        for arm in ARMS:
            p, cls, es = [], [], []
            for seed in SEEDS:
                state = torch.load(ART / f"student-{seed}.pt", weights_only=True)
                model = EndpointStudent(state["x"], 6)
                model.load_state_dict(state[arm])
                draws = sample_student(model.eval(), x, noise)
                # Check the exact published comparison for the original seed.
                prob = response(draws[:, :64, :5], currents).mean(1)
                if arm == "warm" and seed == 71:
                    with np.load("docs/response-transfer/" + split + ".npz") as a:
                        np.testing.assert_array_equal(a["diffusion"], prob)
                p.append(prob)
                cls.append((0.5 + (draws[:, :, 5] >= 0.5).sum(1)) / 129)
                es.append(
                    energy_loss(
                        torch.from_numpy(draws[:, :, :5]), torch.from_numpy(u).float()
                    ).numpy()
                )
            results[arm + "/p"] = np.stack(p)
            results[arm + "/class"] = np.stack(cls)
            results[arm + "/energy"] = np.stack(es)
        np.savez_compressed(
            DOC / f"teacher-{split}.npz", truth=truth, label=d["label"], **results
        )
        loss = {k: (results[k + "/p"] - truth) ** 2 for k in ARMS}
        sums = {}
        for k in ARMS:
            delta = loss["warm"][:, :, 1] - loss[k][:, :, 1]
            sums[k] = {
                "brier": loss[k].mean((0, 1)).tolist(),
                "primary_by_seed": loss[k][:, :, 1].mean(1).tolist(),
                "accuracy": float(
                    ((results[k + "/class"] >= 0.5) == d["label"]).mean()
                ),
                "energy": float(results[k + "/energy"].mean()),
                "warm_minus_seed": delta.mean(1).tolist(),
                "warm_minus": paired(delta.mean(0)),
            }
        summary[split] = sums
        print(split, sums["scratch"]["warm_minus"], flush=True)
    (DOC / "teacher.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    p.add_argument("--seed", type=int, choices=SEEDS, default=71)
    a = p.parse_args()
    torch.set_num_threads(1)
    from numba import set_num_threads

    set_num_threads(3)
    if a.stage == "fit":
        fit(a.seed)
    else:
        evaluate()
