#!/usr/bin/env bash
# Build an isolated learner on top of the serving Conda interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# )) && [[ $# != 2 || $1 != --download || ! $2 =~ ^(ui-tars|gui-owl)$ ]]; then
    echo "Usage: bash scripts/setup_train.sh [--download gui-owl|ui-tars]" >&2
    exit 2
fi
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$PWD/.cache/pip}
export TMPDIR=${TMPDIR:-$PWD/.cache/tmp}
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
default_vllm=/root/autodl-tmp/gui-agent/conda/envs/vllm/bin/python
local_python="$PWD/.conda-serve/bin/python"
if [[ -n ${SERVING_PYTHON:-} ]]; then
    serving_python="$SERVING_PYTHON"
elif [[ -x "$local_python" ]]; then
    serving_python="$local_python"
elif [[ ${PARL_NEW_ENV:-0} == 1 ]]; then
    serving_python=""
elif [[ -x "$default_vllm" ]]; then
    serving_python="$default_vllm"
elif [[ -n ${CONDA_PREFIX:-} && -x "$CONDA_PREFIX/bin/vllm" ]]; then
    serving_python="$CONDA_PREFIX/bin/python"
else
    serving_python=""
fi
if [[ -z "$serving_python" ]]; then
    conda_bin=${CONDA_EXE:-conda}
    command -v "$conda_bin" >/dev/null || {
        echo 'Install Conda or set SERVING_PYTHON to a Python 3.12 Conda interpreter with vLLM 0.11.0.' >&2
        exit 1
    }
    export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-$PWD/.cache/conda}
    "$conda_bin" create -y -p "$PWD/.conda-serve" python=3.12 pip
    serving_python="$local_python"
fi
if [[ "$serving_python" == "$local_python" ]]; then
    "$serving_python" -m pip install -r requirements-serve.txt
fi
# Caller-provided and shared serving environments are read only.
"$serving_python" -B - <<'PY'
import sys
from importlib.metadata import version
if sys.version_info[:2] != (3, 12) or sys.prefix != sys.base_prefix:
    raise SystemExit("SERVING_PYTHON must be a Python 3.12 Conda interpreter, not a nested venv")
for name, wanted in (("vllm", "0.11.0"), ("torch", "2.8.0"), ("transformers", "4.56.2"), ("openai", "1.109.1")):
    actual = version(name)
    if actual.split("+")[0] != wanted:
        raise SystemExit(f"{name}=={actual}, expected {wanted}. Use a clean Conda environment.")
PY
vllm_bin=$("$serving_python" -c 'import sysconfig; print(sysconfig.get_path("scripts")+"/vllm")')
[[ -x "$vllm_bin" ]] || { echo "Missing $vllm_bin" >&2; exit 1; }
"$serving_python" -m venv --system-site-packages "$PWD/.venv-train"
py="$PWD/.venv-train/bin/python"
"$py" -m pip install -r requirements-train.txt
ln -sfn "$vllm_bin" "$PWD/.venv-train/bin/vllm"
owl_deps=$("$py" -B -c 'from uitars_gigpo.models import GUI_OWL; print(GUI_OWL.dependencies)')
if [[ ! -d "$owl_deps/transformers/models/qwen3_vl" ]]; then
    "$py" -m pip install --no-deps --target "$owl_deps" transformers==4.57.1
fi
# Check both actor imports without allocating a GPU, loading weights or contacting a judge.
for pair in "4.56.2:" "4.57.1:$owl_deps"; do
    CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH="${pair#*:}" "$py" -B - "${pair%%:*}" <<'PY'
import sys, torch, transformers
from uitars_gigpo.actor import ScreenshotActor
if transformers.__version__ != sys.argv[1] or torch.version.cuda != "12.8":
    raise SystemExit(f"Unexpected Transformers {transformers.__version__} or CUDA build {torch.version.cuda}")
print(f"OK: {ScreenshotActor.__name__}, torch {torch.__version__}, transformers {transformers.__version__}")
PY
done
touch .venv-train/.parl-ready
if [[ $# == 2 ]]; then
    "$py" -B -m uitars_gigpo.preflight --download --model "$2"
fi
