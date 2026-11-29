#!/bin/bash
# Stop the Roihu chat job and the SSH tunnel started by demo_start.sh (stops GPU billing).
# The DESDEO API and web UI are stopped with Ctrl+C in their terminals.
set -uo pipefail

STATE_DIR=${STATE_DIR:-$HOME/.cache/xnimbus-demo}
HOST=${ROIHU_HOST:-roihu-gpu.csc.fi}  # not $HOST: zsh sets that to this Mac's name

if [[ -f "$STATE_DIR/tunnel" ]]; then
    kill "$(<"$STATE_DIR/tunnel")" 2>/dev/null && echo "Tunnel closed."
    rm -f "$STATE_DIR/tunnel"
fi
if [[ -f "$STATE_DIR/job" ]]; then
    job=$(<"$STATE_DIR/job")
    : "${ROIHU_USER:?Set ROIHU_USER to cancel job $job}"
    if ssh -o BatchMode=yes -o ConnectTimeout=20 "$ROIHU_USER@$HOST" "scancel $job"; then
        echo "Job $job cancelled."
        rm -f "$STATE_DIR/job"
    else
        echo "Could not cancel job $job. Do it in the Roihu web shell: scancel $job" >&2
        exit 1
    fi
fi
rm -f "$STATE_DIR/env" "$STATE_DIR/mode"
echo "Demo stopped."
