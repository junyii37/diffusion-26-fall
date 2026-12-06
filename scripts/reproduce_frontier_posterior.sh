#!/usr/bin/env bash
# Rebuild independent parameter truths and scores with frozen models, or refit
# into a separate directory and evaluate the newly trained weights.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=${1:-replay}
run_dir=${2:-runs/frontier-posterior-reproduction}
out_dir=${3:-runs/frontier-posterior-report}
mkdir -p "$run_dir/fits" "$out_dir"
sha256sum --check artifacts/frontier/SHA256SUMS
tar -xzf artifacts/frontier/frozen-fits.tar.gz -C "$run_dir/fits" ./flow.pt
case "$mode" in
  replay)
    fit_dir=artifacts/frontier
    cp docs/frontier/{design-shift-lock,replication-lock,reference-mixture-71,reference-mixture-83,reference-mixture-97}.json "$out_dir/"
    ;;
  train)
    fit_dir="$run_dir/balanced-fits"
    for seed in 71 83 97; do
      folder=$fit_dir
      if [[ $seed != 71 ]]; then folder="$fit_dir/seed-$seed"; fi
      for kind in flow diffusion; do
        python -m a2.frontier_design_fit "$kind" --seed "$seed" --run "$run_dir" --out "$folder"
      done
      python -m a2.frontier_condisim --seed "$seed" --run "$run_dir" --out "$folder"
    done
    python -m a2.frontier_design_shift calibration --run "$run_dir" --out "$out_dir" --artifacts "$fit_dir"
    python -m a2.frontier_replication lock --run "$run_dir" --out "$out_dir" --artifacts "$fit_dir"
    for seed in 71 83 97; do
      python -m a2.frontier_reference_mix calibrate --run "$run_dir" --out "$out_dir" --artifacts "$fit_dir" --seed "$seed"
    done
    ;;
  *) echo "Expected replay or train" >&2; exit 2 ;;
esac
args=(--run "$run_dir" --out "$out_dir" --artifacts "$fit_dir")
python -m a2.frontier_parameters --run "$run_dir" --out "$out_dir"
python -m a2.frontier_design_shift confirm "${args[@]}"
for study in replication precision; do
  python -m a2.frontier_replication prepare --study "$study" "${args[@]}"
  for seed in 71 83 97; do
    python -m a2.frontier_replication evaluate --study "$study" --seed "$seed" "${args[@]}"
  done
  python -m a2.frontier_replication report --study "$study" "${args[@]}"
done
for seed in 71 83 97; do
  python -m a2.frontier_reference_mix evaluate --seed "$seed" "${args[@]}"
done
python -m a2.frontier_reference_mix report "${args[@]}"
