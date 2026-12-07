#!/bin/bash
# Fetch XNIMBUS chat JSONL logs and SQLite DB snapshots from CSC Roihu /scratch and analyze them locally.
#
#   bash scripts/xnimbus_eval/roihu/fetch_logs.sh
#   bash scripts/xnimbus_eval/roihu/fetch_logs.sh --job 3718264
#   bash scripts/xnimbus_eval/roihu/fetch_logs.sh --export-cases logs/roihu/candidates.json
#   bash scripts/xnimbus_eval/roihu/fetch_logs.sh --no-analyze --out-dir ./my-logs
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

JOB_ID=""
OUT_DIR="$REPO_DIR/logs/roihu"
ANALYZE=true
EXPORT_CASES=""

usage() {
    cat <<'EOF'
Usage: fetch_logs.sh [--job <JOB_ID>] [--out-dir <DIR>] [--no-analyze] [--export-cases <PATH>]

Pull XNIMBUS chat JSONL logs and SQLite DB snapshots stored on CSC Roihu (/scratch) and
summarize them with scripts/xnimbus_eval/analyze_chat_logs.py.
EOF
}

while (($# > 0)); do
    case "$1" in
        --job)
            [[ $# -ge 2 ]] || { echo "Missing value for --job" >&2; exit 2; }
            JOB_ID=$2
            shift 2
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --out-dir" >&2; exit 2; }
            OUT_DIR=$2
            shift 2
            ;;
        --no-analyze)
            ANALYZE=false
            shift
            ;;
        --export-cases)
            [[ $# -ge 2 ]] || { echo "Missing value for --export-cases" >&2; exit 2; }
            EXPORT_CASES=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

need_account
REMOTE_DIR="/scratch/$PROJECT/$ROIHU_USER/xnimbus-chat-logs"

if [[ -n "$JOB_ID" ]]; then
    remote_files=$(roihu "ls -1 '$REMOTE_DIR'/chat-$JOB_ID.jsonl '$REMOTE_DIR'/desdeo-$JOB_ID.db 2>/dev/null || true")
else
    remote_files=$(roihu "ls -1 '$REMOTE_DIR'/chat-*.jsonl '$REMOTE_DIR'/desdeo-*.db 2>/dev/null || true")
fi

if [[ -z "$remote_files" ]]; then
    echo "No logs or DB snapshots found on Roihu in $REMOTE_DIR."
    exit 0
fi

mkdir -p "$OUT_DIR"
chmod 700 "$OUT_DIR"

while IFS= read -r rfile; do
    [[ -n "$rfile" ]] || continue
    scp -q -o BatchMode=yes -o ConnectTimeout=20 "$ROIHU_USER@$HOST:$rfile" "$OUT_DIR/"
done <<<"$remote_files"

shopt -s nullglob
if [[ -n "$JOB_ID" ]]; then
    jsonl_files=("$OUT_DIR"/chat-"$JOB_ID".jsonl)
    db_files=("$OUT_DIR"/desdeo-"$JOB_ID".db)
else
    jsonl_files=("$OUT_DIR"/chat-*.jsonl)
    db_files=("$OUT_DIR"/desdeo-*.db)
fi
shopt -u nullglob

echo "Fetched files into $OUT_DIR:"
for f in "${jsonl_files[@]}" "${db_files[@]}"; do
    echo "  - $f"
done

[[ "$ANALYZE" == true ]] || exit 0

if [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
    PY="$REPO_DIR/.venv/bin/python"
else
    PY=$(command -v python3 || true)
fi
[[ -n "$PY" ]] || { echo "No python3 found to run analyze_chat_logs.py" >&2; exit 1; }

cmd=("$PY" "$REPO_DIR/scripts/xnimbus_eval/analyze_chat_logs.py")
if ((${#jsonl_files[@]} > 0)); then
    cmd+=(--jsonl "${jsonl_files[@]}")
elif ((${#db_files[@]} > 0)); then
    cmd+=(--db "${db_files[@]}")
else
    exit 0
fi
[[ -z "$EXPORT_CASES" ]] || cmd+=(--export-cases "$EXPORT_CASES")

"${cmd[@]}"
