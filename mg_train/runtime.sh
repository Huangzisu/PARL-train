# Sourced from the repository root. The sampler and learner use separate environments.
export MG="$PWD"
export MG_MODEL="${MG_MODEL:-gui-owl}"
case "$MG_MODEL" in gui-owl|ui-tars) ;; *) echo 'MG_MODEL must be gui-owl or ui-tars' >&2; exit 2;; esac
export PYTHONNOUSERSITE=1
export PARL_TRAIN_PYTHON="${PARL_TRAIN_PYTHON:-$MG/parl/.venv-train/bin/python}"
export VLLM_BIN="${VLLM_BIN:-$MG/parl/.venv-train/bin/vllm}"
export HF_HOME="${HF_HOME:-$MG/.local/cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$MG/.local/cache/vllm}"
export TMPDIR="$MG/.local/tmp"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-${no_proxy:-}}"
export no_proxy="$NO_PROXY"
export MG_WEB_PORT="${MG_WEB_PORT:-4180}" MG_API_PORT="${MG_API_PORT:-4181}"
for port in "$MG_WEB_PORT" "$MG_API_PORT"; do
    [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port < 65536)) || { echo "Invalid port $port" >&2; exit 2; }
done
[[ $MG_WEB_PORT != "$MG_API_PORT" ]] || { echo 'Use distinct web and gateway ports' >&2; exit 2; }
