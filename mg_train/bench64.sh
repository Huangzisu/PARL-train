#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source mg_train/runtime.sh
bash mg_train/setup.sh
bash mg_train/web.sh
source mg_train/env.sh
export SERVE_MAX_NUM_SEQS=64
exec python -u -m mg_train.probe
