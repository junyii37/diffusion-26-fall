#!/usr/bin/env bash
set -euo pipefail
mode=${1:-replay}
run_dir=${2:-runs/closed-loop-replay}
out=$run_dir/report
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$mode" in
  replay) art=artifacts/closed-loop; sha256sum -c docs/closed-loop/weights.sha256 ;;
  train)
    art=$run_dir/models
    python -m a2.closed_loop_fit forward --artifacts "$art"
    for seed in 71 83 97; do
      python -m a2.closed_loop_fit posterior --artifacts "$art" --seed "$seed"
    done ;;
  *) echo "Expected replay or train" >&2; exit 2 ;;
esac
python -m a2.closed_loop_data --out "$run_dir/fresh.npz"
for seed in 71 83 97; do
  python -m a2.closed_loop_eval --run "$run_dir" --artifacts "$art" --seed "$seed"
done
python -m a2.closed_loop_report --run "$run_dir" --doc "$out"
python -m a2.closed_loop_data --seed 9103443 --out "$run_dir/confirm.npz"
python -m a2.closed_loop_static --run "$run_dir" --artifacts "$art" --doc "$out"
python -m a2.closed_loop_data --size 1024 --seed 5119378 --out "$run_dir/horizon.npz"
python -m a2.closed_loop_horizon --run "$run_dir" --artifacts "$art" --doc "$out"
python -m a2.closed_loop_synapse simulate --run "$run_dir"
python -m a2.closed_loop_synapse assess --run "$run_dir" --doc "$out"
python -m a2.closed_loop_latency --run "$run_dir" --artifacts "$art" --doc "$out"
python -m a2.closed_loop_figure --doc "$out"
