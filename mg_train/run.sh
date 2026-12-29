#!/usr/bin/env bash
# One launcher for the MobileGym experiment. Production sampling stays on the same machine.
set -euo pipefail
cd "$(dirname "$0")/.."
source mg_train/runtime.sh
model=$MG_MODEL
if [[ ${1:-} == --help ]]; then
    echo "MG_MODEL=gui-owl MG_CONCURRENCY=64 bash mg_train/run.sh [--max-batches 1] [--stop-after-policy N]"
    exit
fi
for opt in "$@"; do
    case "$opt" in
        --run-dir*|--model*|--bridge-port*|--serve-port*)
            echo "Use MG_MODEL and MG_RUN_NAME for this isolated experiment." >&2; exit 2;;
    esac
done
run_name=${MG_RUN_NAME:-$model-mobilegym-s42}
[[ "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
export MG_CONCURRENCY=${MG_CONCURRENCY:-64}
[[ "$MG_CONCURRENCY" =~ ^[1-9][0-9]?$ ]] && (( MG_CONCURRENCY <= 64 )) || exit 2
export SERVE_MAX_NUM_SEQS="$MG_CONCURRENCY"
bash mg_train/setup.sh
command -v nvidia-smi >/dev/null || { echo 'Training requires two NVIDIA GPUs' >&2; exit 1; }
for gpu in 0 1; do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if (( used > 2048 )); then
        echo "GPU $gpu is busy ($used MiB). Finish or pause the other experiment before launching." >&2
        exit 1
    fi
done
bash mg_train/web.sh
cd parl
exec bash scripts/run_online.sh --model "$model" --run-dir "run/$run_name" \
    --bridge-port 18211 --serve-port 18200 --keep-merged 1 --shared-anchor --nokl "$@"
