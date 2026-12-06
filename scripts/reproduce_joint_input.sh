#!/usr/bin/env bash
set -euo pipefail
mode=${1:-replay}
run_dir=${2:-runs/joint-input-replay}
out_dir=$run_dir/report
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out_dir"
case "$mode" in
  replay) model_dir=artifacts/joint-input ;;
  train) model_dir=$run_dir/models ;;
  *) echo "Expected replay or train" >&2; exit 2 ;;
esac
for split in train valid; do
  python -m a2.joint_input_data "$split" --run "$run_dir"
done
if [[ "$mode" == train ]]; then
  for seed in 71 83 97; do
    python -m a2.joint_input_fit --seed "$seed" --run "$run_dir" --artifacts "$model_dir"
  done
fi
python -m a2.joint_input_report freeze --run "$run_dir" --artifacts "$model_dir" --doc "$out_dir"
if [[ "$mode" == replay ]]; then
  cmp docs/joint-input/freeze.json "$out_dir/freeze.json"
fi
for split in test shift; do
  python -m a2.joint_input_data "$split" --run "$run_dir"
done
for seed in 71 83 97; do
  python -m a2.joint_input_eval evaluate --seed "$seed" --run "$run_dir" --artifacts "$model_dir"
done
python -m a2.joint_input_report aggregate --run "$run_dir" --artifacts "$model_dir" --doc "$out_dir"
for seed in 71 83 97; do
  python -m a2.joint_input_probe run --seed "$seed" --run "$run_dir" --artifacts "$model_dir"
done
python -m a2.joint_input_probe report --run "$run_dir" --doc "$out_dir"
python -m a2.joint_input_latency --run "$run_dir" --artifacts "$model_dir" --doc "$out_dir"
