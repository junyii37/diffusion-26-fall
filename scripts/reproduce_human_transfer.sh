#!/usr/bin/env bash
# From the repository root, in the project Python environment.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
transfer_run=${1:-runs/human-transfer}
transfer_output=${2:-docs/cross-current/human}
mkdir -p "$transfer_run"
(cd artifacts/cross-current && sha256sum --check SHA256SUMS)
cp artifacts/cross-current/{bank.npz,posterior-71.pt,posterior-83.pt,posterior-97.pt} "$transfer_run/"
python -m a2.cross_current_human --run "$transfer_run"
python -m a2.cross_current_human_score --run "$transfer_run" --output "$transfer_output"
