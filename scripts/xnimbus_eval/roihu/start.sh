#!/bin/bash
# Start the XNIMBUS app and its chat model, and print the address to open.
#
#   bash scripts/xnimbus_eval/roihu/start.sh            # everything on a Roihu GPU node (default)
#   bash scripts/xnimbus_eval/roihu/start.sh --sync     # same, after copying the current code to Roihu
#   bash scripts/xnimbus_eval/roihu/start.sh --local    # fallback: Ollama, API and web UI on this Mac
#   bash scripts/xnimbus_eval/roihu/start.sh --colab <url> <api_key>  # fallback: Colab GPU model + local Mac app
#
# Stop everything with stop.sh. Settings: see common.sh (account) and demo_start.sh (MODEL, HOURS, …).
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

wait_port() {  # port seconds pid label
    for _ in $(seq 1 "$2"); do
        curl -sf -m 3 --noproxy 'localhost,127.0.0.1' -o /dev/null "http://localhost:$1/" && return 0
        [[ "$1" == 8000 ]] && curl -sf -m 3 --noproxy 'localhost,127.0.0.1' -o /dev/null "http://localhost:$1/docs" && return 0
        kill -0 "$3" 2>/dev/null || { echo "$4 stopped; see its log in $STATE_DIR" >&2; return 1; }
        sleep 1
    done
    echo "$4 did not start in $2 s; see its log in $STATE_DIR" >&2
    return 1
}

start_local_servers() {  # label
    local label=$1 port
    for port in 8000 5173; do
        if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
            echo "Port $port is already in use; run stop.sh first (or stop that program)." >&2
            exit 1
        fi
    done
    # Detached from this terminal and its output pipe; stop.sh stops them by these PIDs.
    nohup bash "$ROIHU_DIR/demo_api.sh" </dev/null >"$STATE_DIR/api.log" 2>&1 &
    echo $! >"$STATE_DIR/api.pid"
    (cd webui && API_BASE_URL=http://127.0.0.1:8000 VITE_API_URL=/api exec nohup npm run dev -- --port 5173 --strictPort </dev/null >"$STATE_DIR/webui.log" 2>&1) &
    echo $! >"$STATE_DIR/webui.pid"
    wait_port 8000 120 "$(<"$STATE_DIR/api.pid")" "DESDEO API"
    wait_port 5173 120 "$(<"$STATE_DIR/webui.pid")" "Web UI"
    echo
    echo "  App:   http://localhost:5173/home"
    echo "  Login: analyst / analyst      (model: $label)"
    echo "  Stop:  bash scripts/xnimbus_eval/roihu/stop.sh"
}

case "${1:-}" in
    --local)
        bash "$ROIHU_DIR/demo_start.sh" --local
        start_local_servers "local Ollama"
        ;;
    --colab)
        bash "$ROIHU_DIR/demo_start.sh" --colab "${2:-}" "${3:-}"
        start_local_servers "Colab GPU"
        ;;
    ""|--sync)
        need_account
        if [[ "${1:-}" == "--sync" ]]; then
            demo_dir=/scratch/$PROJECT/$ROIHU_USER/DESDEO-demo
            CODE_DIR=$demo_dir bash "$ROIHU_DIR/sync_code.sh"
            roihu "PROJECT=$PROJECT CODE_DIR=$demo_dir bash $demo_dir/scripts/xnimbus_eval/roihu/setup_webui.sh" \
                | grep -vE 'npm (warn|notice)'
        fi
        bash "$ROIHU_DIR/demo_start.sh" --app
        echo
        echo "  App:   http://localhost:5173/home"
        echo "  Login: analyst / $(<"$STATE_DIR/app-password")"
        echo "  Stop:  bash scripts/xnimbus_eval/roihu/stop.sh"
        echo "  Idle:  offloads model after ${IDLE_SLEEP_MINUTES:-10}m, stops GPU job after ${IDLE_TIMEOUT_MINUTES:-15}m"
        echo "  Logs:  bash scripts/xnimbus_eval/roihu/fetch_logs.sh"
        ;;
    *)
        echo "Usage: start.sh [--sync | --local | --colab <url> <api_key>]" >&2
        exit 2
        ;;
esac
