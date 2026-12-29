# Browser-only environment. Do not prepend Chromium libraries to the CUDA processes.
export MG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TMPDIR="$MG/.local/tmp" PIP_CACHE_DIR="$MG/.local/cache/pip"
export PLAYWRIGHT_BROWSERS_PATH="$MG/.local/browsers" npm_config_cache="$MG/.local/cache/npm"
export PUPPETEER_CACHE_DIR="$MG/.local/cache/puppeteer"
export PATH="$MG/.local/venv/bin:$PATH"
export LD_LIBRARY_PATH="$MG/.local/libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export FONTCONFIG_FILE="$MG/.local/fonts.conf"
export PYTHONNOUSERSITE=1
