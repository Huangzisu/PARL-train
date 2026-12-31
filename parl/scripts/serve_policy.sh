#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")/.." && pwd)
version=${1:-base}
model_name=${POLICY_MODEL_NAME:-ui-tars-1.5-7b}
[[ "$version" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "Invalid policy version" >&2; exit 2; }
if [[ "$version" == base ]]; then
  model_dir=${POLICY_BASE_MODEL:-${UITARS_MODEL:-${PARL_DATA_ROOT:-/root/autodl-tmp}/ui-tars/models/UI-TARS-1.5-7B}}
else
  checkpoint_dir="${CHECKPOINT_ROOT:-$project_dir/run/checkpoints}/$version"
  [[ -f "$checkpoint_dir/batch.json" ]] || { echo "Missing committed policy: $checkpoint_dir" >&2; exit 1; }
  model_dir="$checkpoint_dir/merged"
  if [[ ! -d "$model_dir" && "$model_name" == ui-tars-1.5-7b ]]; then
    "${PARL_TRAIN_PYTHON:-$project_dir/.venv-train/bin/python}" -m uitars_gigpo.resident "$checkpoint_dir"
  fi
  [[ -f "$model_dir/config.json" ]] || { echo "Missing merged weights: $model_dir" >&2; exit 1; }
fi
export CUDA_VISIBLE_DEVICES=${SERVE_GPU:-0}
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
export HF_HUB_OFFLINE=1
vllm_bin=${VLLM_BIN:-$project_dir/.venv-train/bin/vllm}
mm_args=()
residency=(--gpu-memory-utilization 0.90)
if [[ -n ${PARL_RECEIPTS:-} ]]; then
  [[ "$version" == base && "${#devices[@]}" == 4 && "$model_name" == ui-tars-1.5-7b ]] || exit 2
  export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
  residency=(--gpu-memory-utilization 0.40 --api-server-count 1
             --worker-extension-cls uitars_gigpo.resident.PolicyWorker
             --middleware uitars_gigpo.resident.policy_gate)
fi
if [[ -n ${POLICY_MM_KWARGS:-} ]]; then
  mm_args=(--mm-processor-kwargs "$POLICY_MM_KWARGS")
fi
exec "$vllm_bin" serve "$model_dir" \
  --served-model-name "$model_name--$version" "$model_name" \
  "${mm_args[@]}" \
  --host 127.0.0.1 --port "${SERVE_PORT:-8000}" --tensor-parallel-size 1 \
  --data-parallel-size "${#devices[@]}" \
  --dtype bfloat16 --max-model-len 16384 "${residency[@]}" \
  --max-num-batched-tokens 8192 \
  --max-num-seqs "${SERVE_MAX_NUM_SEQS:-64}" --limit-mm-per-prompt '{"image":1,"video":0}'
