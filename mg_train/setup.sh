#!/usr/bin/env bash
# Prepare the same split Python environments, web build and fixed inputs as the training server.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then echo "Use bash mg_train/setup.sh --help" >&2; exit 2; fi
case "${1:-}" in
    --help|-h) echo 'MG_MODEL=gui-owl bash mg_train/setup.sh [--web-only|--rebuild-web]'; exit 0;;
    ""|--web-only|--rebuild-web) ;;
    *) echo "Unknown option $1" >&2; exit 2;;
esac
unset JUDGE_API_KEY JUDGE_BASE_URL JUDGE_MODEL
source mg_train/runtime.sh
export CUDA_VISIBLE_DEVICES="" PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p .local/{tmp,logs,cache,libs}
if [[ -n ${PARL_DATA_ROOT:-} && $PARL_DATA_ROOT != /* ]]; then
    echo 'Use an absolute path for PARL_DATA_ROOT.' >&2
    exit 2
fi
(cd parl && sha256sum -c experiment.sha256)
if [[ ${1:-} != --web-only && ${1:-} != --rebuild-web ]]; then
    if [[ $PARL_TRAIN_PYTHON == "$MG/parl/.venv-train/bin/python" ]] &&
       [[ ! -f parl/.venv-train/.parl-ready || ! -x $PARL_TRAIN_PYTHON || ! -x $VLLM_BIN ]]; then
        bash parl/scripts/setup_train.sh
    fi
    for binary in "$PARL_TRAIN_PYTHON" "$VLLM_BIN"; do
        [[ -x $binary ]] || { echo "Missing executable $binary" >&2; exit 1; }
    done
    (cd parl && "$PARL_TRAIN_PYTHON" -B -m uitars_gigpo.preflight --model "$MG_MODEL" --download)
fi
for command in curl tar openssl dpkg-deb; do
    command -v "$command" >/dev/null || { echo "Please install $command" >&2; exit 1; }
done
if [[ $(uname -sm) != "Linux x86_64" ]]; then echo 'Requires Linux x86_64' >&2; exit 1; fi
# Downloads are staged and checked before extraction. Never replace an existing user file.
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status; }
fetch() {
    local dest=$1 sha=$2 url
    shift 2
    if [[ -f $dest ]]; then
        verify "$sha" "$dest" || { echo "Checksum mismatch for $dest" >&2; return 1; }
        return
    fi
    for url in "$@"; do
        if curl -fLSs --retry 3 --connect-timeout 20 -C - -o "$dest.part" "$url"; then
            if verify "$sha" "$dest.part"; then mv "$dest.part" "$dest"; return; fi
            echo "Checksum mismatch for $dest.part" >&2
            mv "$dest.part" "$dest.bad-$$"
        fi
    done
    echo "Download failed for $dest. Supply a verified local copy or retry." >&2
    return 1
}
if [[ ! -d mobilegym-data && ! -L mobilegym-data ]]; then
    archive="${MG_DATA_ARCHIVE:-$MG/.local/cache/mobilegym-data.tar.gz}"
    fetch "$archive" 933a8499c71450f135eda70f9107af72b56b42181fc62de76ed1aa4c513a603c \
      "${MG_DATA_URL:-https://github.com/Purewhiter/mobilegym/releases/download/data-v0.1.0/mobilegym-data-v0.1.0.tar.gz}"
    stage=$(mktemp -d "$TMPDIR/data.XXXXXX")
    tar -xzf "$archive" --no-same-owner -C "$stage"
    mv -T "$stage/mobilegym-data" mobilegym-data
    rmdir "$stage"
fi
for name in map redbook bilibili ebay spotify themes wallpapers; do
    [[ -d mobilegym-data/$name ]] || { echo "Missing mobilegym-data/$name" >&2; exit 1; }
done
if [[ ${1:-} != --rebuild-web && -f .local/web-ready && -s dist/index.html &&
      -x .local/venv/bin/python && -x .local/libs/usr/sbin/nginx && -s .local/fonts.conf && -d .local/browsers ]]; then
    exit 0
fi
py="${MG_PYTHON:-$PARL_TRAIN_PYTHON}"
if [[ ! -x $py ]]; then py=python3.12; fi
if [[ ! -x .local/venv/bin/python ]]; then
    "$py" -c 'import sys; assert sys.version_info[:2]==(3,12), "Select Python 3.12 with MG_PYTHON"'
    "$py" -m venv .local/venv
fi
source mg_train/env.sh
python -m pip install -r mg_train/requirements-local.txt
# Extract only into the project, without starting a system nginx or changing apt settings.
while read -r sha path; do
    pkg=".local/cache/${path##*/}"
    fetch "$pkg" "$sha" "${MG_UBUNTU_MIRROR:-https://repo.huaweicloud.com/ubuntu}/$path" \
        "https://archive.ubuntu.com/ubuntu/$path"
    dpkg-deb -x "$pkg" .local/libs
done < mg_train/jammy.sha256
printf '<fontconfig><include>/etc/fonts/fonts.conf</include><dir>%s/.local/libs/usr/share/fonts</dir><cachedir>%s/.local/cache/fonts</cachedir></fontconfig>\n' \
    "$MG" "$MG" > "$FONTCONFIG_FILE"
.local/libs/usr/sbin/nginx -v
python -m playwright install --only-shell chromium
python - <<'PY'
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
    browser.close()
PY
PUPPETEER_SKIP_DOWNLOAD=true npm ci --no-audit --no-fund --prefer-offline
echo 'Building MobileGym. Log in .local/logs/build.log'
npm run build >.local/logs/build.log 2>&1 || { tail -40 .local/logs/build.log; exit 1; }
test -s dist/index.html
python -B -m parl.uitars_gigpo.fixed_plan
python -B -c 'import mg_train.sample, scripts.server.api_gateway'
touch .local/web-ready
echo 'MobileGym is ready.'
