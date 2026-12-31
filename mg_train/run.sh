#!/usr/bin/env bash
# One launcher for the MobileGym experiment. Production sampling stays on the same machine.
set -euo pipefail
cd "$(dirname "$0")/.."
source mg_train/runtime.sh
model=$MG_MODEL
if [[ ${1:-} == --help ]]; then
    echo "MG_MODEL=gui-owl MG_CONCURRENCY=64 bash mg_train/run.sh [--max-batches 1] [--stop-after-policy N]"
    echo "MG_MODEL=ui-tars MG_GPUS=4 MG_RESIDENT=1 MG_GRAD_CHECKPOINTING=0 bash mg_train/run.sh"
    echo "UI-TARS defaults to MG_REWARD_MODE=verified in a new queue; legacy selects the original."
    echo "Optional: MG_REPLAY_STREAMS=2 MG_REPLAY_PAIR_TOKENS=5600 for concurrent UI-TARS replay"
    exit
fi
for opt in "$@"; do
    case "$opt" in
        --run-dir*|--model*|--bridge-port*|--serve-port*)
            echo "Use MG_MODEL and MG_RUN_NAME for this isolated experiment." >&2; exit 2;;
    esac
done
mode=${MG_REWARD_MODE:-legacy}
if [[ "$model" == ui-tars ]]; then mode=${MG_REWARD_MODE:-verified}; fi
case "$mode" in
    legacy) default_name="$model-mobilegym-s42";;
    verified) [[ "$model" == ui-tars ]] || { echo 'verified requires UI-TARS' >&2; exit 2; }
              default_name="$model-mobilegym-s42-verified";;
    *) echo 'MG_REWARD_MODE must be verified or legacy' >&2; exit 2;;
esac
export MG_REWARD_MODE="$mode"
run_name=${MG_RUN_NAME:-$default_name}
[[ "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
unset MG_SHUFFLE_PLAN
if [[ -f "$PWD/parl/run/$run_name/shuffle.json" ]]; then
    export MG_SHUFFLE_PLAN="$PWD/parl/run/$run_name/shuffle.json"
fi
export MG_CONCURRENCY=${MG_CONCURRENCY:-64}
[[ "$MG_CONCURRENCY" =~ ^[1-9][0-9]?$ ]] && (( MG_CONCURRENCY <= 64 )) || exit 2
export MG_GPUS=${MG_GPUS:-2}
case "${MG_RESIDENT:-0}" in
    0) ;;
    1) [[ "$MG_GPUS" == 4 && "$model" == ui-tars ]] || {
        echo "MG_RESIDENT=1 requires MG_MODEL=ui-tars MG_GPUS=4" >&2; exit 2; };;
    *) echo "MG_RESIDENT must be 0 or 1" >&2; exit 2;;
esac
case "${MG_REPLAY_STREAMS:-1}" in
    1) ;;
    2) [[ "$model" == ui-tars && "${MG_GRAD_CHECKPOINTING:-1}" == 0 &&
          "${MG_REPLAY_PAIR_TOKENS:-5600}" =~ ^[1-9][0-9]*$ ]] || {
        echo "Two replay streams require UI-TARS, MG_GRAD_CHECKPOINTING=0 and a positive token budget" >&2; exit 2; };;
    *) echo "MG_REPLAY_STREAMS must be 1 or 2" >&2; exit 2;;
esac
case "$MG_GPUS" in
    2) gpus=(0 1);;
    4) gpus=(0 1 2 3);;
    *) echo 'MG_GPUS must be 2 or 4' >&2; exit 2;;
esac
export SERVE_MAX_NUM_SEQS="$MG_CONCURRENCY"
bash mg_train/setup.sh
command -v nvidia-smi >/dev/null || { echo "Training requires $MG_GPUS NVIDIA GPUs" >&2; exit 1; }
for gpu in "${gpus[@]}"; do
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
