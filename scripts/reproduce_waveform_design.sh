#!/usr/bin/env bash
set -euo pipefail
mode=${1:-replay}
work=${2:-runs/waveform-replay}
doc="$work/report"
mkdir -p "$doc"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$mode" in
    replay)
        art=artifacts/waveform-design
        sha256sum -c docs/waveform-design/weights.sha256
        python -m a2.waveform_data train test repeat joint-test joint-repeat --run "$work"
        ;;
    train)
        art="$work/models"
        python -m a2.waveform_data train validation design test repeat joint-test joint-repeat --run "$work"
        python -m a2.waveform_fit --run "$work" --art "$art"
        python -m a2.waveform_eval freeze --run "$work" --art "$art" --doc "$doc"
        python -m a2.waveform_joint freeze --run "$work" --art "$art" --doc "$doc"
        ;;
    *) echo "Expected replay or train" >&2; exit 2 ;;
esac
python -m a2.waveform_eval evaluate --run "$work" --art "$art" --doc "$doc"
python -m a2.waveform_repeats --run "$work" --art "$art" --doc "$doc"
python -m a2.waveform_joint evaluate --run "$work" --art "$art" --doc "$doc"
python -m a2.waveform_policy benchmark --run "$work" --art "$art" --doc "$doc"
python -m a2.waveform_figure --doc "$doc"
