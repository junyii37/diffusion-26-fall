#!/usr/bin/env bash
# Run from the project root in the environment described in README.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 71 83 97; do
    original="runs/replication/seed-$seed/full-8192"
    if [[ ! -f "$original/models.pt" || ! -f "$original/posteriors.npz" ]]; then
        python -m a2.replication --seed "$seed"
    fi
    python -m a2.extended_models --seed "$seed"
    python -m a2.extended_evaluation --seed "$seed"
    python -m a2.extended_evaluation --consistency --seed "$seed"
    python -m a2.analytic_benchmark --seed "$seed"
    python -m a2.analytic_benchmark --consistency --seed "$seed"
    python -m a2.stimulus_transfer --seed "$seed"
done
python -m a2.allen_cohort
for seed in 71 83 97; do
    python -m a2.allen_student --seed "$seed"
done
for seed in 71 83 97; do
    python -m a2.extended_evaluation --timing --seed "$seed"
done
python -m a2.extended_report
