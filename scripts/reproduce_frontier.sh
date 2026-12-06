#!/usr/bin/env bash
# Use the project Python environment. "replay" uses the exact fitted models;
# "train" repeats development model fitting before blind prediction.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=${1:-replay}
run_dir=${2:-runs/frontier-reproduction}
output_dir=${3:-runs/frontier-reproduction-report}
mkdir -p "$run_dir/fits" "$output_dir"
case "$mode" in
  replay)
    sha256sum --check artifacts/frontier/SHA256SUMS
    tar -xzf artifacts/frontier/frozen-fits.tar.gz -C "$run_dir/fits"
    cp artifacts/frontier/frozen-flow-proposals.npz "$run_dir/fits/"
    cp docs/frontier/{lock,development}.json "$output_dir/"
    ;;
  train)
    mkdir -p "$run_dir/synthetic"
    cp artifacts/cross-current/bank.npz "$run_dir/synthetic/"
    python -m a2.frontier_proposals --run "$run_dir"
    for source in none abc diff; do
      python -m a2.frontier_fit --run "$run_dir" --mechanism "$source"
    done
    python -m a2.frontier_flow --run "$run_dir" --bank "$run_dir/synthetic"
    python -m a2.frontier_refine --run "$run_dir"
    python -m a2.frontier_sampler --run "$run_dir"
    python -m a2.frontier_boost --run "$run_dir"
    python -m a2.frontier_inverse --run "$run_dir"
    python -m a2.frontier_compare --run "$run_dir" --out "$output_dir"
    ;;
  *) echo "Expected replay or train" >&2; exit 2 ;;
esac
python -m a2.frontier_blind predict --run "$run_dir" --out "$output_dir"
python -m a2.frontier_blind score --run "$run_dir" --out "$output_dir"
