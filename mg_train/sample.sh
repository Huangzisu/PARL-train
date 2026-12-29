#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source mg_train/env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$MG"
exec python -u -m mg_train.sample "$@"
