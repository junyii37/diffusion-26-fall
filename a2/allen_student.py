"""Fit eight-parameter distilled and refined students with identical protocol conditioning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sbi.inference import NPSE
from threadpoolctl import threadpool_limits

from . import hh
from .allen_cohort import CELLS, DRAWS, bank, design, load_cell
from .allen_forecast import HIGH, LOW, early_batch, intervals, sample, stimulus_features
from .extended_evaluation import posterior_metrics
from .extended_models import fit_energy
from .models import builders, fit_student, to_conductance, to_latent
from .replication import SEEDS


@torch.no_grad()
def student_draws(net, context, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(context, dtype=torch.float32).repeat_interleave(DRAWS, dim=0)
    noise = torch.randn(len(x), len(LOW))
    z = torch.cat([net(n, c) for n, c in zip(noise.split(512), x.split(512))])
    return to_conductance(z, LOW, HIGH).numpy().reshape(len(context), DRAWS, len(LOW))


def run(folder, seed):
    torch.set_num_threads(1)
    # Protocol order, data, seeds and optimization match the cohort teacher run.
    banks = [bank((folder, entry)) for entry in CELLS]
    params, inputs, context, protocol = design(banks)
    x = torch.tensor(inputs, dtype=torch.float32)
    theta = to_latent(torch.from_numpy(params), LOW, HIGH)
    audit_x, audit_theta = [], []
    for entry, proto in zip(CELLS, protocol):
        v, current, dt, on, off = load_cell(folder, entry)
        mid = (on + off) // 2
        rng = np.random.default_rng([entry[0], 6601])
        t = rng.uniform(LOW, HIGH, (64, len(LOW)))
        f = early_batch((t, rng.integers(2**32, size=len(t)), current[: mid + 1], dt, v[0], on, mid))
        audit_x.extend(np.column_stack((f, np.tile(proto, (len(f), 1)))))
        audit_theta.extend(t)
    audit_x = np.asarray(audit_x)
    audit_theta = np.asarray(audit_theta)
    torch.manual_seed(seed)
    _, builder = builders()
    prior = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(8), torch.ones(8)), 1)
    trainer = NPSE(prior=prior, vf_estimator=builder, show_progress_bars=False)
    trainer.append_simulations(theta, x)
    net = trainer.train(training_batch_size=128, max_num_epochs=80, stop_after_epochs=15).eval()
    train, val = trainer.train_indices, trainer.val_indices
    torch.manual_seed(seed + 1)
    student, _ = fit_student(net, x[train], x[val], 32, 80)
    warm, best_epoch = fit_energy("Energy-warm", student, x, theta, train, val, seed + 6506)
    proposed = {}
    metrics = {}
    for name, network in (("NPSE", net), ("Student", student), ("Energy", warm)):
        if name == "NPSE":
            real = sample(net, context, DRAWS, seed + 6504)
            audit = sample(net, audit_x, DRAWS, seed + 6602)
        else:
            real = student_draws(network, context, seed + 6504)
            audit = student_draws(network, audit_x, seed + 6602)
        proposed[name] = real
        es, covered, width, _ = posterior_metrics(audit, audit_theta, low=LOW, high=HIGH)
        metrics[name] = dict(
            energy=float(es.mean()), coverage90=covered.mean(0).tolist(), width90=width.mean(0).tolist()
        )
    result_dir = folder / f"student-{seed}"
    result_dir.mkdir(exist_ok=True)
    # The old cohort teacher is a reproducibility check on the refitted model.
    old = json.loads((folder / "metrics.json").read_text())
    cells = []
    for i, entry in enumerate(CELLS):
        with np.load(folder / f"replays-{entry[0]}.npz") as saved:
            old_theta = saved[f"theta_NPSE-{seed}"]
            if not np.allclose(old_theta, proposed["NPSE"][i], atol=1e-6, rtol=1e-6):
                raise ValueError("Refitted teacher differs from archived cohort predictions")
        v, current, dt, on, off = load_cell(folder, entry)
        mid = (on + off) // 2
        replay_seeds = np.random.default_rng([entry[0], 6502]).integers(2**32, size=DRAWS)
        item = dict(cell=entry[0], late=old["cells"][i]["late"], predictions={})
        arrays = {}
        for method in ("Student", "Energy"):
            params_i = proposed[method][i]
            late = np.stack(
                [
                    stimulus_features(hh.simulate(t, s, current, dt, v[0]), mid, off, dt)
                    for t, s in zip(params_i, replay_seeds)
                ]
            )
            item["predictions"][method] = intervals(late)
            arrays["theta_" + method] = params_i
            arrays["late_" + method] = late
        np.savez_compressed(result_dir / f"{entry[0]}.npz", noise=replay_seeds, **arrays)
        cells.append(item)
    torch.save(
        dict(
            student=student.state_dict(),
            warm=warm.state_dict(),
            teacher=net.state_dict(),
            build_x=x[train[:32]],
            build_z=theta[train[:32]],
        ),
        result_dir / "models.pt",
    )
    (result_dir / "metrics.json").write_text(
        json.dumps(
            dict(
                seed=seed, audit_n=len(audit_x), audit=metrics, energy_best_epoch=best_epoch, cells=cells
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/allen-cohort"))
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.run, args.seed)
