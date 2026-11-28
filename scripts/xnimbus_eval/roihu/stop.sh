#!/bin/bash
# Stop the XNIMBUS app and chat model started by start.sh: the Roihu job (GPU billing stops), the SSH
# tunnel, and the local API and web UI of --local mode.
#
#   bash scripts/xnimbus_eval/roihu/stop.sh                 # the app and its model
#   bash scripts/xnimbus_eval/roihu/stop.sh --benchmarks    # also cancel running benchmark jobs
set -uo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

kill_tree() {  # npm and uv start child processes (npm → sh → node); stop the children first
    local child
    for child in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$child"; done
    kill "$1" 2>/dev/null
}
for name in api webui; do
    pid_file=$STATE_DIR/$name.pid
    if [[ -f "$pid_file" ]]; then
        kill_tree "$(<"$pid_file")" && echo "Stopped local $name."
        rm -f "$pid_file"
    fi
done

if [[ -f "$STATE_DIR/job" || -f "$STATE_DIR/tunnel" ]]; then
    need_account
    bash "$ROIHU_DIR/demo_stop.sh" || exit 1
else
    rm -f "$STATE_DIR/env" "$STATE_DIR/mode"
    echo "No Roihu app job recorded."
fi

if [[ -n "${ROIHU_USER:-}" ]]; then
    if [[ "${1:-}" == "--benchmarks" ]]; then
        roihu "scancel -u $ROIHU_USER -n xnimbus-bench" && echo "Benchmark jobs cancelled."
    fi
    left=$(roihu "squeue -h -u $ROIHU_USER -o '%i %j %T'" 2>/dev/null || true)
    if [[ -n "$left" ]]; then
        echo "Still on Roihu:"
        echo "$left"
        [[ "${1:-}" == "--benchmarks" ]] || echo "(benchmark jobs keep running; stop them with: stop.sh --benchmarks)"
    else
        echo "Nothing running on Roihu."
    fi
fi
