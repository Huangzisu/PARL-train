#!/usr/bin/env bash
# One foreground controller. Run inside screen to survive an SSH disconnect.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PARL_TRAIN_PYTHON:-$PWD/.venv-train/bin/python}
for arg in "$@"; do
    if [[ $arg == --help || $arg == -h ]]; then
        exec "$python_bin" -m uitars_gigpo.online --help
    fi
done
if [[ -t 0 ]]; then
    if [[ -z ${JUDGE_BASE_URL:-} ]]; then read -r -p 'Judge Base URL > ' JUDGE_BASE_URL; fi
    if [[ -z ${JUDGE_MODEL:-} ]]; then read -r -p 'Judge model > ' JUDGE_MODEL; fi
    if [[ -z ${JUDGE_API_KEY:-} ]]; then
        read -rs -p 'Judge API key > ' JUDGE_API_KEY
        echo
    fi
fi
export JUDGE_BASE_URL JUDGE_MODEL JUDGE_API_KEY
exec "$python_bin" -u -m uitars_gigpo.online "$@"
