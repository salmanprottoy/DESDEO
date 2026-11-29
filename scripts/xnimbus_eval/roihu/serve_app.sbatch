#!/bin/bash
# The whole XNIMBUS demo in one Roihu GPU job: vLLM chat models, DESDEO API and the web UI.
# Normally started by `demo_start.sh --app`; the laptop then needs only one SSH tunnel to the web UI.
# Needs sync_code.sh and setup_webui.sh first.
#
# Only the web UI listens on the node's network address; the model server and the API listen on
# 127.0.0.1. Other cluster users can reach the node, so the web UI login uses the random password in
# $PASSWORD_FILE (mode 600, written by demo_start.sh) instead of the public development password.
# The database is a fresh SQLite file per job. The log prints "ENDPOINT <node>:<port>" and then
# "DEMO READY" once every part answered a request.
#
# MODELS lists the chat models the decision maker can choose from in the web UI, as space-separated
# "served-name=HF-repo@gpu-fraction" entries ("@fraction" is optional, default 0.75). Each model gets its
# own vLLM server with sleep mode, but only one is in GPU memory at a time: each server starts, then
# sleeps (weights moved to the node's CPU memory, GPU freed) before the next starts. Selecting a model in
# the web UI puts the others to sleep and wakes it, which takes seconds. The fraction is what the woken
# model may use of the GPU. The web UI labels them "CSC Roihu · <served-name>".
#SBATCH --job-name=xnimbus-app
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=xnimbus-app-%j.out
set -euo pipefail

PROJECT=${PROJECT:-$SLURM_JOB_ACCOUNT}
CODE_DIR=${CODE_DIR:-/scratch/$PROJECT/$USER/DESDEO-demo}
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$PROJECT/$USER}
NODE_DIR=${NODE_DIR:-/scratch/$PROJECT/$USER/node-v26.13.1}
IPOPT_DIR=${IPOPT_DIR:-/projappl/$PROJECT/$USER/ipopt}
PASSWORD_FILE=${PASSWORD_FILE:-$HOME/.xnimbus-demo-password}
DEFAULT_MODELS="qwen3.5-9b=Qwen/Qwen3.5-9B gemma4-12b=google/gemma-4-12B-it llama3.1-8b=unsloth/Llama-3.1-8B-Instruct"
MODELS=${MODELS:-$DEFAULT_MODELS}
UI_PORT=$((20000 + SLURM_JOB_ID % 20000))
API_PORT=$((UI_PORT + 1))
VLLM_PORT=$((UI_PORT + 2))  # first model; the others use the following ports
RUN_DIR=$TMPDIR/xnimbus-app  # node-local: database and DESDEO's generated user list stay private
PY=$CODE_DIR/.venv/bin/python

[[ -s "$PASSWORD_FILE" ]] || { echo "Password file $PASSWORD_FILE is missing; start with demo_start.sh --app" >&2; exit 1; }
[[ -x "$NODE_DIR/bin/node" && -d "$CODE_DIR/webui/node_modules" ]] \
    || { echo "Node.js or web UI packages missing; run setup_webui.sh" >&2; exit 1; }
# XNIMBUS explanations need Ipopt's Lagrange multipliers; without it the explanation panel stays empty.
export PATH=$IPOPT_DIR/bin:$PATH
ipopt --version >/dev/null 2>&1 || { echo "Ipopt missing at $IPOPT_DIR; run setup_webui.sh" >&2; exit 1; }
mkdir -p "$RUN_DIR"
chmod 700 "$RUN_DIR"

pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
wait_for() {  # label url seconds pid [curl args...]
    local label=$1 url=$2 seconds=$3 pid=$4
    shift 4
    for _ in $(seq 1 "$seconds"); do
        kill -0 "$pid" 2>/dev/null || { echo "$label stopped while starting" >&2; return 1; }
        curl -sf -m 5 "$@" "$url" >/dev/null && { echo "$label ready $(date -Is)"; return 0; }
        sleep 1
    done
    echo "$label did not start in $seconds s" >&2
    return 1
}

echo "ENDPOINT $(hostname):$UI_PORT"

# 1. Chat models, local to the node; the key only guards against other processes on the node.
VLLM_API_KEY=$(openssl rand -hex 24)
export VLLM_API_KEY
# shellcheck source=vllm_common.sh
source "$CODE_DIR/scripts/xnimbus_eval/roihu/vllm_common.sh"
load_vllm_module
export HF_HOME=$SCRATCH_DIR/hf-cache HF_HUB_OFFLINE=1
# Sleep-mode endpoints (/sleep, /wake_up, /is_sleeping) exist only in development mode. The servers listen
# on 127.0.0.1 only; the API calls these endpoints with the same key.
export VLLM_SERVER_DEV_MODE=1
vllm_call() {  # method url
    curl -sf -m 300 -X "$1" -H "Authorization: Bearer $VLLM_API_KEY" "$2"
}
names=() endpoints=()
port=$VLLM_PORT
for entry in $MODELS; do
    spec=${entry%@*}
    fraction=${entry##*@}
    [[ "$fraction" != "$entry" ]] || fraction=0.75
    name=${spec%%=*}
    repo=${spec#*=}
    echo "MODEL $name ($repo, GPU fraction $fraction, port $port)"
    snapshot=$(snapshot_path "$HF_HOME" "$repo")
    # shellcheck disable=SC2046  # model_args intentionally splits into separate arguments
    TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torch-cache-$name apptainer exec --bind="$(csc-common-bind)" "$SIF" \
        vllm serve "$snapshot" --served-model-name "$name" --host 127.0.0.1 --port "$port" \
        --max-model-len 16384 --gpu-memory-utilization "$fraction" --generation-config vllm --enable-sleep-mode \
        $(model_args "$name") >"$RUN_DIR/vllm-$name.log" 2>&1 &
    pids+=($!)
    wait_for "model server $name" "http://127.0.0.1:$port/v1/models" 900 "${pids[-1]}" \
        -H "Authorization: Bearer $VLLM_API_KEY" || { tail -40 "$RUN_DIR/vllm-$name.log"; exit 1; }
    vllm_call POST "http://127.0.0.1:$port/sleep?level=1" >/dev/null \
        || { echo "Model $name could not be put to sleep" >&2; tail -40 "$RUN_DIR/vllm-$name.log"; exit 1; }
    echo "model server $name asleep (weights in CPU memory) $(date -Is)"
    names+=("$name")
    endpoints+=("$name=http://127.0.0.1:$port/v1")
    port=$((port + 1))
done
((${#names[@]} > 0)) || { echo "MODELS is empty" >&2; exit 1; }

# 2. DESDEO API with a fresh database. pydantic settings read these over the config.toml defaults.
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY GEMINI_API_KEY DEEPSEEK_API_KEY GROQ_API_KEY
export DB_DATABASE=sqlite:///$RUN_DIR/desdeo.db
AUTHJWT_SECRET_KEY=$(openssl rand -hex 32)
TEST_USER_ANALYST_PASSWORD=$(<"$PASSWORD_FILE")
export AUTHJWT_SECRET_KEY TEST_USER_ANALYST_PASSWORD
export XNIMBUS_LOCAL_BASE_URL=http://127.0.0.1:$VLLM_PORT/v1
export XNIMBUS_LOCAL_API_KEY=$VLLM_API_KEY
XNIMBUS_LOCAL_MODELS=$(IFS=,; echo "${names[*]}")
XNIMBUS_LOCAL_ENDPOINTS=$(IFS=,; echo "${endpoints[*]}")
export XNIMBUS_LOCAL_MODELS XNIMBUS_LOCAL_ENDPOINTS
export XNIMBUS_LOCAL_LABEL="CSC Roihu"
export XNIMBUS_LOCAL_SWAP=sleep  # the API wakes the selected model and puts the others to sleep
export XNIMBUS_LLM_DEFAULT_PROFILE=local:${names[0]}
export XNIMBUS_LOCAL_THINKING_CONTROL=chat_template
export XNIMBUS_LOCAL_TIMEOUT_SECONDS=120
(cd "$RUN_DIR" && "$PY" -m desdeo.api.db_init_xnimbus >db-init.log 2>&1) || { tail -20 "$RUN_DIR/db-init.log"; exit 1; }
(cd "$CODE_DIR" && exec "$PY" -m uvicorn desdeo.api.app:app --host 127.0.0.1 --port "$API_PORT") \
    >"$RUN_DIR/api.log" 2>&1 &
pids+=($!)
wait_for "DESDEO API" "http://127.0.0.1:$API_PORT/docs" 120 "${pids[-1]}" || { tail -40 "$RUN_DIR/api.log"; exit 1; }

# 3. Web UI (Vite dev server, the setup rehearsed locally); it proxies /api to the API above.
# webui/.env (git-ignored, so not synced) normally sets these: the browser calls /api, which Vite
# proxies to API_BASE_URL; server-side rendering calls API_BASE_URL directly.
export PATH=$NODE_DIR/bin:$PATH API_BASE_URL=http://127.0.0.1:$API_PORT VITE_API_URL=/api
(cd "$CODE_DIR/webui" && exec npx vite dev --host 0.0.0.0 --port "$UI_PORT" --strictPort) \
    >"$RUN_DIR/webui.log" 2>&1 &
pids+=($!)
wait_for "web UI" "http://127.0.0.1:$UI_PORT/" 180 "${pids[-1]}" || { tail -40 "$RUN_DIR/webui.log"; exit 1; }

# 4. End to end on the node: log in through the web UI's proxy and get a model answer.
curl -sf -m 30 -o /dev/null "http://127.0.0.1:$UI_PORT/api/login" \
    --data-urlencode "username=analyst" --data-urlencode "password=$TEST_USER_ANALYST_PASSWORD" \
    || { echo "Login through the web UI failed" >&2; tail -40 "$RUN_DIR/api.log"; exit 1; }
# Each model in turn: wake it alone, ask it, sleep it again; then wake the default model.
for endpoint in "${endpoints[@]}"; do
    name=${endpoint%%=*}
    root=${endpoint#*=}
    root=${root%/v1}
    vllm_call POST "$root/wake_up" >/dev/null || { echo "Model $name did not wake up" >&2; exit 1; }
    curl -sf -m 120 "${endpoint#*=}/chat/completions" -H "Authorization: Bearer $VLLM_API_KEY" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$name\",\"temperature\":0,\"max_tokens\":20,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}]}" \
        >/dev/null || { echo "Model $name did not answer" >&2; exit 1; }
    vllm_call POST "$root/sleep?level=1" >/dev/null || { echo "Model $name did not go back to sleep" >&2; exit 1; }
    echo "model $name answered"
done
first=${endpoints[0]#*=}
vllm_call POST "${first%/v1}/wake_up" >/dev/null || { echo "Default model ${names[0]} did not wake up" >&2; exit 1; }
echo "model ${names[0]} loaded on the GPU; the others sleep until selected"
echo "DEMO READY $(date -Is)"

# Keep the job alive while all three run; if one stops, show why and end the job.
wait -n "${pids[@]}" || true
echo "A demo process stopped $(date -Is)" >&2
tail -20 "$RUN_DIR"/vllm-*.log "$RUN_DIR/api.log" "$RUN_DIR/webui.log" >&2
exit 1
