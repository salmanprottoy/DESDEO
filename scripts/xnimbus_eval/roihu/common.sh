#!/bin/bash
# Shared by start.sh, benchmark.sh and stop.sh (sourced, not run).
# Reads ROIHU_USER and PROJECT from the environment or from $XNIMBUS_ROIHU_CONFIG
# (default ~/.config/xnimbus-roihu.env), so personal account names stay out of the repository:
#
#   mkdir -p ~/.config && printf 'ROIHU_USER=<csc user>\nPROJECT=project_<number>\n' > ~/.config/xnimbus-roihu.env

ROIHU_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$ROIHU_DIR/../../.." && pwd)
CONFIG=${XNIMBUS_ROIHU_CONFIG:-$HOME/.config/xnimbus-roihu.env}
if [[ -f "$CONFIG" ]]; then
    # shellcheck disable=SC1090
    source "$CONFIG"
fi
export ROIHU_USER PROJECT
HOST=${ROIHU_HOST:-roihu-gpu.csc.fi}  # not $HOST: zsh sets that to this Mac's name
STATE_DIR=${STATE_DIR:-$HOME/.cache/xnimbus-demo}
export STATE_DIR HOST

need_account() {
    if [[ -z "${ROIHU_USER:-}" || -z "${PROJECT:-}" ]]; then
        echo "Set ROIHU_USER and PROJECT, e.g. in $CONFIG:" >&2
        echo "  ROIHU_USER=<csc user>" >&2
        echo "  PROJECT=project_<number>" >&2
        exit 1
    fi
}
roihu() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$ROIHU_USER@$HOST" "$@"; }
