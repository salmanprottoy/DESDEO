#!/bin/bash
# Copy this checkout's tracked files to CSC Roihu and record which commit they are.
# Run on your own machine from the repository root (needs a valid Roihu SSH certificate):
#
#   ROIHU_USER=<csc user> PROJECT=project_<number> bash scripts/xnimbus_eval/roihu/sync_code.sh
#
# The copy on Roihu has no git history, so .code-revision.json names the commit, branch and whether
# tracked files had uncommitted changes; benchmark reports read it (desdeo/api/evaluation.py).
# Afterwards the benchmark environment is re-synced against uv.lock (fast when nothing changed).
set -euo pipefail

: "${ROIHU_USER:?Set ROIHU_USER to your CSC user name}"
: "${PROJECT:?Set PROJECT, for example: project_2001234}"
HOST=${ROIHU_HOST:-roihu-gpu.csc.fi}  # not $HOST: zsh sets that to this Mac's name
CODE_DIR=${CODE_DIR:-/projappl/$PROJECT/$ROIHU_USER/DESDEO}
REMOTE=$ROIHU_USER@$HOST

cd "$(git rev-parse --show-toplevel)"
commit=$(git rev-parse HEAD)
branch=$(git rev-parse --abbrev-ref HEAD)
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then dirty=true; else dirty=false; fi
if [[ $dirty == true ]]; then
    echo "Warning: uncommitted changes; reports from this copy will say git_dirty: true." >&2
fi
untracked=$(git ls-files --others --exclude-standard -- desdeo scripts tests datasets)
if [[ -n "$untracked" ]]; then
    printf 'Warning: these untracked files are NOT synced (git add them if they are needed):\n%s\n' "$untracked" >&2
fi

revision=$(mktemp)
trap 'rm -f "$revision"' EXIT
printf '{"commit": "%s", "branch": "%s", "dirty": %s}\n' "$commit" "$branch" "$dirty" >"$revision"

# Tracked files only: no local databases, results, virtual environments or secrets.
git ls-files -z | rsync -a --from0 --files-from=- ./ "$REMOTE:$CODE_DIR/"
rsync -a "$revision" "$REMOTE:$CODE_DIR/.code-revision.json"
# uv.lock is git-ignored in this repository but pins the environment; `uv sync --frozen` needs it.
rsync -a uv.lock "$REMOTE:$CODE_DIR/uv.lock"
echo "Synced $branch @ ${commit:0:8} (dirty: $dirty) to $REMOTE:$CODE_DIR"

# Same environment flags as setup.sh. Older installs put uv in ~/.local/share/bin instead of ~/.local/bin.
ssh "$REMOTE" "cd '$CODE_DIR' && \
    UV=\$(ls ~/.local/bin/uv ~/.local/share/bin/uv 2>/dev/null | head -1) && [ -n \"\$UV\" ] && \
    UV_CACHE_DIR=/scratch/$PROJECT/$ROIHU_USER/uv-cache \
    UV_PYTHON_INSTALL_DIR=/projappl/$PROJECT/$ROIHU_USER/uv-python \
    \$UV sync --frozen --no-dev --no-install-package coco-experiment && \
    .venv/bin/python -c 'import desdeo.api.evaluation as e; print(\"benchmark client OK\", e.CODE_REVISION_FILE)'"
