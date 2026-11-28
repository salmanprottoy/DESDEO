#!/bin/bash
# Start the DESDEO API with the chat model chosen by demo_start.sh (Roihu or local fallback).
# Run from the repository root after demo_start.sh printed READY.
set -euo pipefail

STATE_DIR=${STATE_DIR:-$HOME/.cache/xnimbus-demo}
API_PORT=${API_PORT:-8000}
[[ -f "$STATE_DIR/env" ]] || { echo "Run demo_start.sh first." >&2; exit 1; }
if lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $API_PORT is in use (an API already running?): lsof -nP -iTCP:$API_PORT -sTCP:LISTEN" >&2
    exit 1
fi
# Cloud providers stay off during the demo: only the configured local profile is offered.
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY GEMINI_API_KEY DEEPSEEK_API_KEY GROQ_API_KEY
# shellcheck disable=SC1091
source "$STATE_DIR/env"
echo "Chat model: $XNIMBUS_LOCAL_MODELS via $XNIMBUS_LOCAL_BASE_URL ($(<"$STATE_DIR/mode"))"
exec uv run uvicorn desdeo.api.app:app --port "$API_PORT"
