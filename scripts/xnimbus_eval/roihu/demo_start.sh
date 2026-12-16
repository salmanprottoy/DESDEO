#!/bin/bash
# Start the live XNIMBUS chat model on CSC Roihu and connect this laptop to it, checking every step.
# Run from the repository root:
#
#   ROIHU_USER=<csc user> PROJECT=project_<number> bash scripts/xnimbus_eval/roihu/demo_start.sh
#   ROIHU_USER=… PROJECT=… bash scripts/xnimbus_eval/roihu/demo_start.sh --app   # everything on Roihu
#   bash scripts/xnimbus_eval/roihu/demo_start.sh --local     # fallback: local Ollama, no Roihu
#   bash scripts/xnimbus_eval/roihu/demo_start.sh --colab <url> <api_key>  # fallback: Ollama on Colab GPU
#
# Default mode: only the model runs on Roihu. On success it writes $STATE_DIR/env with the
# XNIMBUS_LOCAL_* settings; start the API with demo_api.sh, which reads that file.
# --app: model, DESDEO API and web UI all run in one Roihu job (serve_app.sbatch); open the printed
# http://localhost:5173 address and log in with the printed password. Needs setup_webui.sh once.
# Stop everything with demo_stop.sh.
#
# Settings (environment): MODEL (served-name=HF repo), MODELS (--app only: the models the DM can pick,
# see serve_app.sbatch; default Qwen 3.5 9B, Gemma 4 12B and Llama 3.1 8B), LOCAL_MODEL (default Ollama tag for --local),
# LOCAL_MODELS (comma-separated Ollama tags exposed in --local), COLAB_MODEL (optional default for --colab),
# LOCAL_PORT (tunnel port, default 8001), QUEUE_TIMEOUT / START_TIMEOUT (seconds), HOURS (job length).
set -euo pipefail

STATE_DIR=${STATE_DIR:-$HOME/.cache/xnimbus-demo}
MODEL=${MODEL:-qwen3.5-9b=Qwen/Qwen3.5-9B}
LOCAL_MODEL=${LOCAL_MODEL:-ministral-3:3b}
LOCAL_MODELS=${LOCAL_MODELS:-ministral-3:3b,qwen3.5:4b,gemma3:4b,llama3.2:3b}
APP=false
[[ "${1:-}" == "--app" ]] && APP=true
if [[ $APP == true ]]; then
    LOCAL_PORT=${LOCAL_PORT:-5173}  # the API's CORS list allows the web UI on 5173
    START_TIMEOUT=${START_TIMEOUT:-2700}  # three models load one after another
    JOB_SCRIPT=serve_app.sbatch LOG_PREFIX=xnimbus-app READY_MARK="DEMO READY"
else
    LOCAL_PORT=${LOCAL_PORT:-8001}
    START_TIMEOUT=${START_TIMEOUT:-600}
    JOB_SCRIPT=serve_chat.sbatch LOG_PREFIX=xnimbus-chat READY_MARK="Application startup complete"
fi
QUEUE_TIMEOUT=${QUEUE_TIMEOUT:-1200}
HOURS=${HOURS:-4}
IDLE_SLEEP_MINUTES=${IDLE_SLEEP_MINUTES:-10}
IDLE_TIMEOUT_MINUTES=${IDLE_TIMEOUT_MINUTES:-15}
HOST=${ROIHU_HOST:-roihu-gpu.csc.fi}  # not $HOST: zsh sets that to this Mac's name

say() { printf '\033[1m[demo]\033[0m %s\n' "$*"; }
fail() {
    printf '\033[31m[demo] FAILED:\033[0m %s\n' "$1" >&2
    [[ -n "${2:-}" ]] && printf '        %s\n' "$2" >&2
    exit 1
}
mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"

write_env() {  # base_url api_key model_id thinking_control [models_csv] [label]
    local models_csv=${5:-$3}
    local label=${6:-}
    umask 077
    cat >"$STATE_DIR/env" <<EOF
export XNIMBUS_LOCAL_BASE_URL=$1
export XNIMBUS_LOCAL_API_KEY=$2
export XNIMBUS_LOCAL_MODELS=$models_csv
export XNIMBUS_LLM_DEFAULT_PROFILE=local:$3
export XNIMBUS_LOCAL_THINKING_CONTROL=$4
export XNIMBUS_LOCAL_TIMEOUT_SECONDS=120
EOF
    if [[ -n "$label" ]]; then
        printf 'export XNIMBUS_LOCAL_LABEL="%s"\n' "$label" >>"$STATE_DIR/env"
    fi
}

chat_check() {  # base_url api_key model_id [extra json] -> prints the answer, fails on error
    local body
    body=$(curl -sf -m 120 --noproxy 'localhost,127.0.0.1' "$1/chat/completions" -H "Authorization: Bearer $2" -H "Content-Type: application/json" \
        -d "{\"model\":\"$3\",\"temperature\":0,\"max_tokens\":20,${4:-}\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}]}") \
        || return 1
    python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip()[:60])' <<<"$body"
}

# ---- fallback: local Ollama ---------------------------------------------------------------
if [[ "${1:-}" == "--local" ]]; then
    command -v ollama >/dev/null || fail "Ollama is not installed." "Install it from https://ollama.com"
    curl -sf -m 5 --noproxy 'localhost,127.0.0.1' http://localhost:11434/api/tags >/dev/null || fail "Ollama is not running." "Open the Ollama app (or run: ollama serve)"
    installed=$(ollama list | awk 'NR>1 {print $1}')
    printf '%s\n' "$installed" | grep -qx "$LOCAL_MODEL" \
        || fail "Ollama model $LOCAL_MODEL is not installed." "Run: ollama pull $LOCAL_MODEL"
    installed_csv=$(python3 -c '
import sys
installed = set(sys.argv[1].splitlines())
seen = []
for item in sys.argv[2].split(","):
    m = item.strip()
    if m and m in installed and m not in seen:
        seen.append(m)
print(",".join(seen))
' "$installed" "$LOCAL_MODEL,$LOCAL_MODELS")
    extra_check=""
    case "$LOCAL_MODEL" in
        qwen3*|gemma4*) extra_check='"reasoning_effort":"none",' ;;
    esac
    say "Checking a chat reply from $LOCAL_MODEL (first load can take ~30 s)…"
    reply=$(chat_check http://localhost:11434/v1 ollama "$LOCAL_MODEL" "$extra_check") \
        || fail "Ollama did not answer."
    say "Model replied: $reply"
    write_env http://localhost:11434/v1 ollama "$LOCAL_MODEL" reasoning_effort "$installed_csv"
    echo "local" >"$STATE_DIR/mode"
    say "READY (local fallback). Next: bash scripts/xnimbus_eval/roihu/demo_api.sh"
    exit 0
fi

# ---- fallback: Google Colab GPU Ollama + tunnel -------------------------------------------
if [[ "${1:-}" == "--colab" ]]; then
    colab_url=${2:-${COLAB_URL:-}}
    colab_key=${3:-${COLAB_API_KEY:-}}
    [[ -n "$colab_url" && -n "$colab_key" ]] \
        || fail "Missing Colab URL or API key." "Usage: demo_start.sh --colab <url> <api_key>"
    colab_url=${colab_url%/}
    colab_url=${colab_url%/v1}

    tags_json=$(curl -sf -m 15 --noproxy 'localhost,127.0.0.1' \
        -H "Authorization: Bearer $colab_key" "$colab_url/api/tags") \
        || fail "Cannot reach Colab Ollama proxy at $colab_url." "Check the URL, API key, and Colab notebook output."

    colab_info=$(python3 -c '
import json, os, sys
data = json.load(sys.stdin)
names = [m["name"] for m in data.get("models", []) if isinstance(m, dict) and m.get("name") and "embed" not in m["name"].lower()]
if not names:
    sys.exit(1)
requested = os.environ.get("COLAB_MODEL", "").strip()
if requested:
    if requested not in names:
        sys.stderr.write(f"Requested COLAB_MODEL={requested!r} is not installed on Colab: {names}\n")
        sys.exit(2)
    default = requested
else:
    default = next((c for c in ("gemma4:12b", "qwen3.5:9b") if c in names), names[0])
ordered = [default] + [n for n in names if n != default]
print(default)
print(",".join(ordered))
' <<<"$tags_json") || fail "No chat models available on Colab Ollama at $colab_url." "Pull a model in the Colab notebook first."

    colab_model=$(printf '%s\n' "$colab_info" | sed -n '1p')
    colab_models_csv=$(printf '%s\n' "$colab_info" | sed -n '2p')
    extra_check=""
    case "$colab_model" in
        qwen3*|gemma4*) extra_check='"reasoning_effort":"none",' ;;
    esac
    say "Checking a chat reply from Colab GPU model ${colab_model}..."
    reply=$(chat_check "$colab_url/v1" "$colab_key" "$colab_model" "$extra_check") \
        || fail "Colab model $colab_model did not answer."
    say "Model replied: $reply"
    write_env "$colab_url/v1" "$colab_key" "$colab_model" reasoning_effort "$colab_models_csv" "Colab GPU"
    (umask 077 && printf '%s\n' "$colab_url" >"$STATE_DIR/colab-url" && printf '%s\n' "$colab_key" >"$STATE_DIR/colab-key")
    echo "colab" >"$STATE_DIR/mode"
    say "READY (Colab GPU: $colab_models_csv; default $colab_model). Next: bash scripts/xnimbus_eval/roihu/demo_api.sh"
    exit 0
fi

# ---- Roihu ---------------------------------------------------------------------------------
: "${ROIHU_USER:?Set ROIHU_USER to your CSC user name}"
: "${PROJECT:?Set PROJECT, for example: project_2001234}"
REMOTE=$ROIHU_USER@$HOST
# --app uses its own copy on /scratch (synced with CODE_DIR=… sync_code.sh): demo changes never touch
# the copy a running benchmark reads its code revision from, and node_modules would not fit the
# /projappl file limit.
if [[ $APP == true ]]; then
    CODE_DIR=${CODE_DIR:-/scratch/$PROJECT/$ROIHU_USER/DESDEO-demo}
else
    CODE_DIR=${CODE_DIR:-/projappl/$PROJECT/$ROIHU_USER/DESDEO}
fi
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30)

if [[ -f "$STATE_DIR/job" ]]; then
    fail "A demo seems to be running already (job $(<"$STATE_DIR/job"))." "Stop it first: bash scripts/xnimbus_eval/roihu/demo_stop.sh"
fi

# 1. SSH certificate: Roihu needs one signed in MyCSC, valid 24 h.
cert=${CERT:-$HOME/.ssh/id_ed25519-cert.pub}
[[ -f "$cert" ]] || fail "No SSH certificate at $cert." \
    "MyCSC → Profile → SSH PUBLIC KEYS → ⋮ → Sign and download, then: mv ~/Downloads/cert.pub $cert"
valid_to=$(ssh-keygen -L -f "$cert" | sed -n 's/.*Valid: from .* to \(.*\)$/\1/p')
expiry=$(date -j -f "%Y-%m-%dT%H:%M:%S" "$valid_to" +%s 2>/dev/null || date -d "$valid_to" +%s)
hours_left=$(((expiry - $(date +%s)) / 3600))
((expiry > $(date +%s))) || fail "SSH certificate expired at $valid_to." "Sign a new one in MyCSC (see above)."
((hours_left >= HOURS)) || say "Warning: certificate expires in ${hours_left} h ($valid_to), before the ${HOURS} h job ends. The tunnel stays up, but new SSH connections will fail then."
say "SSH certificate valid until $valid_to"

# 2. Login works.
"${SSH[@]}" "$REMOTE" true 2>/dev/null || fail "Cannot log in to $HOST." "Check the certificate and your network; try: ssh $REMOTE"
say "Logged in to $HOST"

# 3. API key shared with the job (the GPU node is reachable by other cluster users).
key_file=$STATE_DIR/api-key
if [[ ! -s "$key_file" ]]; then
    (umask 077 && openssl rand -hex 24 >"$key_file")
fi
key=$(<"$key_file")
"${SSH[@]}" "$REMOTE" "umask 077 && cat > ~/.xnimbus-chat-key" <"$key_file"
if [[ $APP == true ]]; then
    # Web UI login for user "analyst"; the node is reachable by other cluster users.
    password_file=$STATE_DIR/app-password
    [[ -s "$password_file" ]] || (umask 077 && openssl rand -base64 18 | tr -d '/+=' >"$password_file")
    "${SSH[@]}" "$REMOTE" "umask 077 && cat > ~/.xnimbus-demo-password" <"$password_file"
fi

# 4. Submit the server job.
job=$("${SSH[@]}" "$REMOTE" "cd '$CODE_DIR' && sbatch --parsable --account='$PROJECT' --time=$HOURS:00:00 \
    --export=ALL,MODEL='$MODEL',MODELS='${MODELS:-}',CODE_DIR='$CODE_DIR',IDLE_SLEEP_MINUTES='$IDLE_SLEEP_MINUTES',IDLE_TIMEOUT_MINUTES='$IDLE_TIMEOUT_MINUTES' scripts/xnimbus_eval/roihu/$JOB_SCRIPT") \
    || fail "sbatch was refused." "Is the code synced? Run sync_code.sh. Billing units left: ssh $REMOTE csc-projects"
echo "$job" >"$STATE_DIR/job"
if [[ $APP == true ]]; then echo "roihu-app" >"$STATE_DIR/mode"; else echo "roihu" >"$STATE_DIR/mode"; fi
if [[ $APP == true ]]; then
    say "Submitted job $job (${MODELS:-default three models}, ${HOURS} h, idle sleep ${IDLE_SLEEP_MINUTES}m / stop ${IDLE_TIMEOUT_MINUTES}m)"
else
    say "Submitted job $job (${MODEL%%=*}, ${HOURS} h)"
fi

# 5. Wait for a GPU.
deadline=$((SECONDS + QUEUE_TIMEOUT))
while :; do
    state=$("${SSH[@]}" "$REMOTE" "squeue -h -j $job -o '%T %R'" 2>/dev/null || true)
    [[ "$state" == RUNNING* ]] && break
    [[ -z "$state" ]] && fail "Job $job ended before it started." "ssh $REMOTE 'cat $CODE_DIR/$LOG_PREFIX-$job.out'"
    ((SECONDS < deadline)) || fail "No GPU after $((QUEUE_TIMEOUT / 60)) min (job $job: $state)." \
        "The queue is busy. Run demo_stop.sh, then use the fallback: demo_start.sh --local"
    say "Waiting for a GPU… ($state)"
    sleep 15
done

# 6. Wait for vLLM to load the model (and, with --app, for the API and web UI).
log=$CODE_DIR/$LOG_PREFIX-$job.out
deadline=$((SECONDS + START_TIMEOUT))
until "${SSH[@]}" "$REMOTE" "grep -q '$READY_MARK' '$log'" 2>/dev/null; do
    if ! "${SSH[@]}" "$REMOTE" "squeue -h -j $job" 2>/dev/null | grep -q .; then
        fail "The model server stopped while loading." "Last lines: ssh $REMOTE 'tail -40 $log'"
    fi
    ((SECONDS < deadline)) || fail "Model did not finish loading in $((START_TIMEOUT / 60)) min." "ssh $REMOTE 'tail -40 $log'"
    say "Starting on the GPU node… (model first, then API and web UI with --app)"
    sleep 15
done
endpoint=$("${SSH[@]}" "$REMOTE" "sed -n 's/^ENDPOINT //p' '$log' | head -1")
[[ "$endpoint" == *:* ]] || fail "Could not read the server address from $log."
say "Server is up at $endpoint"

# 7. Tunnel.
if lsof -nP -iTCP:"$LOCAL_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "Local port $LOCAL_PORT is already in use." "Find it: lsof -nP -iTCP:$LOCAL_PORT -sTCP:LISTEN (or set LOCAL_PORT)"
fi
# nohup: the tunnel must outlive this script and the terminal it was started from.
nohup "${SSH[@]}" -N -o ExitOnForwardFailure=yes -L "$LOCAL_PORT:$endpoint" "$REMOTE" >"$STATE_DIR/tunnel.log" 2>&1 &
echo $! >"$STATE_DIR/tunnel"
if [[ $APP == true ]]; then probe=http://localhost:$LOCAL_PORT/; else probe=http://localhost:$LOCAL_PORT/v1/models; fi
for _ in $(seq 1 30); do
    curl -sf -m 10 --noproxy 'localhost,127.0.0.1' -H "Authorization: Bearer $key" "$probe" >/dev/null && break
    kill -0 "$(<"$STATE_DIR/tunnel")" 2>/dev/null || fail "The SSH tunnel closed."
    sleep 1
done

# 8. End-to-end check through the tunnel.
name=${MODEL%%=*}
if [[ $APP == true ]]; then
    # The job already got a model answer on the node; here: the web UI and a login through it.
    curl -sf -m 60 --noproxy 'localhost,127.0.0.1' -o /dev/null "http://localhost:$LOCAL_PORT/" || fail "The web UI does not load through the tunnel."
    curl -sf -m 30 --noproxy 'localhost,127.0.0.1' -o /dev/null "http://localhost:$LOCAL_PORT/api/login" --data-urlencode "username=analyst" \
        --data-urlencode "password=$(<"$password_file")" || fail "Login through the tunnel failed."
    say "READY. Job $job runs until $(date -v+"${HOURS}"H +%H:%M 2>/dev/null || date -d "+$HOURS hours" +%H:%M)."
    say "Open http://localhost:$LOCAL_PORT  and log in as: analyst / $(<"$password_file")"
    exit 0
fi
# Same thinking switch DESDEO sends to vLLM (desdeo/api/llm_config.py); ignored by other model templates.
reply=$(chat_check "http://localhost:$LOCAL_PORT/v1" "$key" "$name" '"chat_template_kwargs":{"enable_thinking":false},') \
    || fail "The model did not answer through the tunnel."
say "Model replied: $reply"
write_env "http://localhost:$LOCAL_PORT/v1" "$key" "$name" chat_template
say "READY. Job $job runs until $(date -v+"${HOURS}"H +%H:%M 2>/dev/null || date -d "+$HOURS hours" +%H:%M)."
say "Next: bash scripts/xnimbus_eval/roihu/demo_api.sh   (and the web UI: cd webui && npm run dev -- --port 5173)"
