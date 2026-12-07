"""Matched conditional-density and residual-transport baselines on the earlier 2D, 7D and 9D tasks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sbi.neural_nets import posterior_nn

from . import hh
from .active_data import ART, DOC, RUN
from .closed_loop_report import paired
from .conditional_bench import (
    AdjustedBank,
    Mixture,
    density_moments,
    mixture_fit,
    optimize,
    student_moments,
)
from .cross_current_fit import context
from .data import generate
from .extended_models import load as old_two
from .frontier_condisim import load as condisim
from .frontier_data import ROOT as FRONTIER
from .frontier_design_fit import FAMILIES, training_pairs
from .frontier_design_shift import (
    energy,
    frozen_models,
    mixture,
    samples,
    score_weights,
    simulate_truths,
    truth_data,
)
from .frontier_reference_mix import POOL
from .joint_input_data import simulate_one
from .joint_input_fit import load as old_seven
from .models import EndpointStudent
from .waveform_eval import sample_student

TASKS = ("two", "seven", "nine")
OLD = Path("runs/cross-current")
FD = Path("docs/frontier")
HIST = ART / "history"
HROOT = RUN / "history"
METHODS = ("one-step", "MDN5", "spline-flow", "adjusted-MDN", "adjusted-student")
POOLS = {"diffusion-pool": METHODS, "non-diffusion-pool": ("MDN5", "spline-flow", "adjusted-MDN")}


def prep(task, out):
    """Export the existing seed-71 student's exact fit split; freeze new calibration/test draws."""
    out.mkdir(parents=True, exist_ok=True)
    aux = {}
    if task == "two":
        nets, ck, _ = old_two(Path("runs"), 71)
        student = nets["Energy-warm"]

        def unpack(d, suffix):
            return d["x_" + suffix], (d["theta_" + suffix] - hh.LOW) / (hh.HIGH - hh.LOW)

        with np.load("runs/replication/seed-71/full-8192/data.npz") as z:
            x, u = unpack(z, "train")
        tr, va = ck["train_indices"], ck["val_indices"]
        xt, ut, xv, uv = x[tr], u[tr], x[va], u[va]
        with np.load("runs/extension/seed-71/holdout/data.npz") as z:
            xo, uo = unpack(z, "test")
        folder = HROOT / "two-fresh"
        generate(folder, 512, 1024, 71035001)
        with np.load(folder / "data.npz") as z:
            xc, uc = unpack(z, "train")
            xf, uf = unpack(z, "test")
    elif task == "seven":
        student = old_seven(Path("artifacts/joint-input"), 71)["one-step"]

        def block(split):
            with np.load(Path("runs/joint-input") / f"{split}.npz") as z:
                return z["full"], z["unit"]

        (xt, ut), (xv, uv), (xo, uo) = [block(s) for s in ("train", "valid", "test")]
        rng = np.random.default_rng(71035003)
        new = rng.random((1536, 7))
        seeds = rng.integers(2**32, size=len(new))
        with ProcessPoolExecutor(2) as pool:
            full, _ = zip(
                *pool.map(
                    simulate_one,
                    zip(new, seeds, np.zeros(len(new), bool), strict=True),
                    chunksize=16,
                ),
                strict=True,
            )
        xc, xf = np.split(np.stack(full), [512])
        uc, uf = np.split(new, [512])
    else:
        (nets, _) = frozen_models(Path("artifacts/frontier"))
        student = nets["one-step"]
        x, z, tr, va = training_pairs(FRONTIER, OLD)
        u = torch.special.ndtr(z.double()).numpy()
        xt, ut, xv, uv = x[tr].numpy(), u[tr], x[va].numpy(), u[va]

        def combine(d):
            return np.concatenate([context(d[f][1], d[f][2]) for f in FAMILIES]), np.concatenate(
                [d[f][0] for f in FAMILIES]
            )

        xc, uc = combine(truth_data(FRONTIER, OLD, "calibration", 2))
        xf, uf = combine(simulate_truths(FRONTIER, OLD, 71035007, 512, 2))
        with np.load(FD / "precision-truth.npz") as z:
            xo, uo = combine(
                {f: [z[f + "-" + k] for k in ("true", "currents", "counts")] for f in FAMILIES}
            )
    np.savez_compressed(
        out / f"{task}-data.npz",
        tx=xt,
        tu=ut,
        vx=xv,
        vu=uv,
        cx=xc,
        cu=uc,
        ox=xo,
        ou=uo,
        fx=xf,
        fu=uf,
        **aux,
    )
    torch.save(student.state_dict(), out / f"{task}-student.pt")


def spline(tx, tu):
    from scipy.special import ndtri

    b = posterior_nn(model="nsf", hidden_features=32, num_transforms=3, num_bins=8)
    return b(
        torch.tensor(ndtri(np.clip(tu, 1e-8, 1 - 1e-8)), dtype=torch.float32),
        torch.tensor(tx, dtype=torch.float32),
    )


def fit(task, art):
    from scipy.special import ndtri

    with np.load(art / f"{task}-data.npz") as z:
        tx, tu, vx, vu = (z[k] for k in ("tx", "tu", "vx", "vu"))
    start = perf_counter()
    mdn, em = mixture_fit(tx, tu, vx, vu)
    torch.manual_seed(71)
    nsf = spline(tx, tu)
    nsf, ef = optimize(
        nsf,
        tx,
        ndtri(tu.clip(1e-8, 1 - 1e-8)),
        vx,
        ndtri(vu.clip(1e-8, 1 - 1e-8)),
        lambda m, x, y: m.loss(y, condition=x).mean(),
        71,
        epochs=45,
        batch=384,
    )
    torch.save(
        {"mdn": mdn.state_dict(), "spline": nsf.state_dict(), "epochs": [em, ef]},
        art / f"{task}-fits.pt",
    )
    print("historical fit", task, em, ef, round(perf_counter() - start), flush=True)


@torch.inference_mode()
def ddim(model, x, steps, n, seed):
    """Deterministic DDIM update on the frozen reference beta schedule, eta=0."""
    generator = torch.Generator().manual_seed(seed)
    times = np.linspace(len(model.beta) - 1, 0, steps).round().astype(int)
    batches = []
    for chunk in torch.as_tensor(x, dtype=torch.float32).split(24):
        c = ((chunk - model.mean_x) / model.sd_x).repeat_interleave(n, dim=0)
        y = torch.randn(len(c), len(model.mean_p), generator=generator)
        for j, t in enumerate(times):
            a = model.abar[t]
            pred = model(y, c, torch.full((len(y),), int(t)))
            x0 = (y - (1 - a).sqrt() * pred) / a.sqrt()
            prev = model.abar[times[j + 1]] if j + 1 < len(times) else torch.tensor(1.0)
            y = prev.sqrt() * x0 + (1 - prev).sqrt() * pred
        batches.append(
            (y * model.sd_p + model.mean_p).clamp(0, 1).reshape(len(chunk), n, -1).numpy()
        )
    return np.concatenate(batches)


class HistModels:
    def __init__(self, task, art):
        with np.load(art / f"{task}-data.npz") as z:
            tx, tu = z["tx"], z["tu"]
        self.task, self.d = task, tu.shape[1]
        self.student = EndpointStudent(torch.as_tensor(tx[:32], dtype=torch.float32), self.d)
        self.student.load_state_dict(torch.load(art / f"{task}-student.pt", weights_only=True))
        states = torch.load(art / f"{task}-fits.pt", weights_only=True)
        self.mdn = Mixture(torch.tensor(tx[:32], dtype=torch.float32), self.d)
        self.mdn.load_state_dict(states["mdn"])
        self.nsf = spline(tx[:64], tu[:64])
        self.nsf.load_state_dict(states["spline"])
        self.nsf.eval()
        self.banks = {
            k: AdjustedBank(tx, tu, m)
            for k, m in (
                ("adjusted-student", partial(student_moments, self.student)),
                ("adjusted-MDN", partial(density_moments, self.mdn)),
            )
        }

    @torch.inference_mode()
    def predict(self, x, n, seed):
        noise = np.random.default_rng(seed).standard_normal((len(x), n, self.d)).astype(np.float32)
        tx = torch.as_tensor(x, dtype=torch.float32)
        torch.manual_seed(seed)
        sf = [self.nsf.sample((n,), condition=c).transpose(0, 1) for c in tx.split(48)]
        p = {
            "one-step": sample_student(self.student, tx.numpy(), noise),
            "MDN5": self.mdn.draws(x, n, seed),
            "spline-flow": torch.special.ndtr(torch.cat(sf).double()).numpy(),
        }
        p.update({k: v.sample(x, n, seed) for k, v in self.banks.items()})
        return p


def run(task, stage, art, doc):
    nets = HistModels(task, art)
    doc.mkdir(parents=True, exist_ok=True)
    cp = art / f"{task}-pools.json"
    with np.load(art / f"{task}-data.npz") as z:
        if stage == "freeze":
            p = nets.predict(z["cx"], 128, 811017)
            cfg = {k: score_weights([(z["cu"], p)], names) for k, names in POOLS.items()}
            cp.write_text(json.dumps(cfg, indent=2) + "\n")
            return
        weights = json.loads(cp.read_text())
        summary, scores = {}, {}
        if task == "nine":
            base = condisim(Path("artifacts/frontier"))
            old_models = frozen_models(Path("artifacts/frontier"))
            refw = json.loads((FD / "reference-mixture-71.json").read_text())["weights"]
            oldw = json.loads((FD / "replication-lock.json").read_text())["71"]["weights"][
                "diffusion-mixture"
            ]
        for part in ("o", "f"):
            x, u = z[part + "x"], z[part + "u"]
            pieces = [(0, len(u))] if task != "nine" else [(0, len(u) // 2), (len(u) // 2, len(u))]
            for j, (lo, hi) in enumerate(pieces):
                key = ("historical" if part == "o" else "fresh") + (
                    "-" + str(j + 1) if task == "nine" else ""
                )
                truth = u[lo:hi]
                results = {}
                # Stream to cap memory on the full 8,192-cell test.
                for start in range(lo, hi, 256):
                    b = x[start : min(hi, start + 256)]
                    salt = 720131 + start
                    n = 256 if task == "two" else 128
                    pred = nets.predict(b, n, salt)
                    for k, w in weights.items():
                        pred[k] = mixture(pred, w, salt + 1)
                    if task == "nine":
                        pred["DDIM8"] = ddim(base, b, 8, n, salt)
                        if part == "f":
                            old = samples(old_models, b[:, :3], np.expm1(b[:, 3:]), salt)
                            pred["original-one-step-pool"] = mixture(old, oldw, salt + 8)
                            pred["adjusted-ABC"] = old["adjusted-ABC"]
                            marks = {k: np.full((len(b), n, 1), k == "ConDiSim") for k in POOL}
                            use = mixture(marks, refw, salt + 9)[:, :, 0]
                            old["ConDiSim"] = base.selected_posterior(
                                torch.tensor(b), use, seed=salt + 10
                            ).clip(0, 1)
                            pred["ConDiSim300-pool"] = mixture(old, refw, salt + 9)
                    for k, v in pred.items():
                        results.setdefault(k, []).append(energy(v, u[start : start + len(b)]))
                result = {k: np.concatenate(v) for k, v in results.items()}
                if task == "nine" and part == "o":
                    with np.load(FD / "reference-mixture-scores.npz") as zref:
                        result["ConDiSim300-pool"] = zref[FAMILIES[j]][0]
                    with np.load(FD / "precision-scores.npz") as zref:
                        result["original-one-step-pool"] = zref[
                            FAMILIES[j] + "/diffusion-mixture/energy"
                        ][0]
                        result["adjusted-ABC"] = zref[FAMILIES[j] + "/adjusted-ABC/energy"][0]
                if task == "seven" and part == "o":
                    # Exact frozen cohort; full 7D energy values are separately stored by the old evaluator.
                    with np.load("docs/joint-input/scores.npz") as old:
                        for method in (
                            "flow",
                            "adjusted-abc",
                            "scratch",
                            "teacher",
                            "abc",
                            "prior",
                        ):
                            name = f"test/{method}/joint_energy"
                            if name in old.files:
                                result[method] = old[name][0]
                if task == "two" and part == "o":
                    with np.load(art / "two-published-192.npz") as old:
                        ref = {k: v[:192] for k, v in result.items()}
                        ref.update({k: old[k] for k in old.files})
                        summary["published-192"] = {
                            "n": 192,
                            "means": {k: float(v.mean()) for k, v in ref.items()},
                        }
                        scores.update({"published-192/" + k: v for k, v in ref.items()})
                summary[key] = {
                    "n": len(truth),
                    "means": {k: float(v.mean()) for k, v in result.items()},
                    "diffusion_pool_minus": {
                        k: paired(result["diffusion-pool"] - v) for k, v in result.items()
                    },
                }
                scores.update({key + "/" + k: v for k, v in result.items()})
                print(task, key, summary[key]["means"], flush=True)
    (doc / f"history-{task}.json").write_text(
        json.dumps({"weights": weights, "results": summary}, indent=2) + "\n"
    )
    np.savez_compressed(doc / f"history-{task}-scores.npz", **scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "freeze", "score"))
    p.add_argument("tasks", nargs="+", choices=TASKS)
    p.add_argument("--art", type=Path, default=HIST)
    p.add_argument("--doc", type=Path, default=DOC)
    args = p.parse_args()
    torch.set_num_threads(1)
    for t in args.tasks:
        if args.stage == "prepare":
            prep(t, args.art)
        elif args.stage == "fit":
            fit(t, args.art)
        else:
            run(t, args.stage, args.art, args.doc)
