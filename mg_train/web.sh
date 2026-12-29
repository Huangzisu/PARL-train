#!/usr/bin/env bash
# Keep the simulator and gateway private to this machine and this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
source mg_train/runtime.sh
source mg_train/env.sh
unset JUDGE_API_KEY JUDGE_BASE_URL JUDGE_MODEL
nginx="$MG/.local/libs/usr/sbin/nginx"
ng="$MG/.nginx"
mkdir -p "$ng"/{logs,temp,ssl}
web_url="https://127.0.0.1:$MG_WEB_PORT"
api_url="http://127.0.0.1:$MG_API_PORT"
# Debian's nginx opens the system log before reading our project-local log path.
nginx_ctl() {
    local log="$ng/logs/launcher.log"
    "$nginx" -p "$ng/" -c "$ng/nginx.run.conf" "$@" 2>"$log" || {
        cat "$log" >&2
        return 1
    }
}
owns_pid() {
    local pid
    [[ -s $1 ]] || return 1
    read -r pid < "$1" || [[ -n $pid ]] || return 1
    [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/cmdline ]] || return 1
    grep -qaF -- "$2" "/proc/$pid/cmdline"
}
if [[ ${1:-} == stop ]]; then
    if owns_pid "$ng/nginx.pid" "$ng/nginx.run.conf"; then
        nginx_ctl -s quit
    fi
    if owns_pid "$ng/api.pid" "$MG/scripts/server/api_gateway.py"; then
        kill -TERM "$(cat "$ng/api.pid")"
    fi
    exit 0
fi
test -s dist/index.html || { echo 'Run bash mg_train/setup.sh first' >&2; exit 1; }
if ! owns_pid "$ng/nginx.pid" "$ng/nginx.run.conf"; then
    if [[ ! -s $ng/ssl/localhost.key || ! -s $ng/ssl/localhost.crt ]]; then
        openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=localhost \
            -addext 'subjectAltName=DNS:localhost,IP:127.0.0.1' \
            -keyout "$ng/ssl/localhost.key" -out "$ng/ssl/localhost.crt" 2>/dev/null
    fi
    cp .local/libs/etc/nginx/mime.types "$ng/"
    # For an AutoDL checkout under /root the worker needs access to a mode-0700 parent.
    {
        if ((EUID == 0)); then echo 'user root;'; fi
        sed -e "s|__NGINX_DIR__|$ng|g;s|__MIME_TYPES__|$ng/mime.types|g;s|__ROOT__|$MG|g" \
            -e "s/listen __PORT__ ssl/listen 127.0.0.1:$MG_WEB_PORT ssl http2/; /http2 on;/d; s/__API_PORT__/$MG_API_PORT/g" \
            "$ng/nginx.source.conf"
    } > "$ng/nginx.run.conf"
    nginx_ctl -t
    nginx_ctl
fi
if ! owns_pid "$ng/api.pid" "$MG/scripts/server/api_gateway.py"; then
    if curl --noproxy '*' -sS --max-time 2 "$api_url/" >/dev/null 2>&1; then
        echo "Gateway port $MG_API_PORT already in use by a different process." >&2
        exit 1
    fi
    setsid env PYTHONPATH="$MG" python "$MG/scripts/server/api_gateway.py" --port "$MG_API_PORT" \
        --workers 4 </dev/null >>"$ng/logs/api_gateway.log" 2>&1 &
    echo $! > "$ng/api.pid"
fi
if ! curl --noproxy '*' --retry 10 --retry-connrefused --retry-delay 1 --max-time 5 -s "$api_url/" >/dev/null; then
    echo "Gateway unavailable. Check $ng/logs/api_gateway.log" >&2
    exit 1
fi
curl --noproxy '*' -kfsS --max-time 5 "$web_url/" >/dev/null
owns_pid "$ng/api.pid" "$MG/scripts/server/api_gateway.py"
echo "MobileGym $web_url"
