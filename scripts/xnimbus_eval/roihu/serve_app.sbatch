#!/bin/bash
# The whole XNIMBUS demo in one Roihu GPU job: vLLM chat model, DESDEO API and the web UI.
# Normally started by `demo_start.sh --app`; the laptop then needs only one SSH tunnel to the web UI.
# Needs sync_code.sh and setup_webui.sh first.
#
# Only the web UI listens on the node's network address; the model server and the API listen on
# 127.0.0.1. Other cluster users can reach the node, so the web UI login uses the random password in
# $PASSWORD_FILE (mode 600, written by demo_start.sh) instead of the public development password.
# The database is a fresh SQLite file per job. The log prints "ENDPOINT <node>:<port>" and then
# "DEMO READY" once every part answered a request.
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
MODEL=${MODEL:-qwen3.5-9b=Qwen/Qwen3.5-9B}
name=${MODEL%%=*}
repo=${MODEL#*=}
UI_PORT=$((20000 + SLURM_JOB_ID % 20000))
API_PORT=$((UI_PORT + 1))
VLLM_PORT=$((UI_PORT + 2))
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
echo "MODEL $name"

# 1. Chat model, local to the node; the key only guards against other processes on the node.
VLLM_API_KEY=$(openssl rand -hex 24)
export VLLM_API_KEY
# shellcheck source=vllm_common.sh
source "$CODE_DIR/scripts/xnimbus_eval/roihu/vllm_common.sh"
load_vllm_module
export HF_HOME=$SCRATCH_DIR/hf-cache HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torch-cache
snapshot=$(snapshot_path "$HF_HOME" "$repo")
# shellcheck disable=SC2046  # model_args intentionally splits into separate arguments
apptainer exec --bind="$(csc-common-bind)" "$SIF" vllm serve "$snapshot" \
    --served-model-name "$name" --host 127.0.0.1 --port "$VLLM_PORT" \
    --max-model-len 16384 --gpu-memory-utilization 0.85 --generation-config vllm \
    $(model_args "$name") >"$RUN_DIR/vllm.log" 2>&1 &
pids+=($!)
wait_for "model server" "http://127.0.0.1:$VLLM_PORT/v1/models" 900 "${pids[-1]}" \
    -H "Authorization: Bearer $VLLM_API_KEY" || { tail -40 "$RUN_DIR/vllm.log"; exit 1; }

# 2. DESDEO API with a fresh database. pydantic settings read these over the config.toml defaults.
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY GEMINI_API_KEY DEEPSEEK_API_KEY GROQ_API_KEY
export DB_DATABASE=sqlite:///$RUN_DIR/desdeo.db
AUTHJWT_SECRET_KEY=$(openssl rand -hex 32)
TEST_USER_ANALYST_PASSWORD=$(<"$PASSWORD_FILE")
export AUTHJWT_SECRET_KEY TEST_USER_ANALYST_PASSWORD
export XNIMBUS_LOCAL_BASE_URL=http://127.0.0.1:$VLLM_PORT/v1
export XNIMBUS_LOCAL_API_KEY=$VLLM_API_KEY
export XNIMBUS_LOCAL_MODELS=$name
export XNIMBUS_LLM_DEFAULT_PROFILE=local:$name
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
curl -sf -m 120 "http://127.0.0.1:$VLLM_PORT/v1/chat/completions" -H "Authorization: Bearer $VLLM_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$name\",\"temperature\":0,\"max_tokens\":20,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}]}" \
    >/dev/null || { echo "The model did not answer" >&2; exit 1; }
echo "DEMO READY $(date -Is)"

# Keep the job alive while all three run; if one stops, show why and end the job.
wait -n "${pids[@]}" || true
echo "A demo process stopped $(date -Is)" >&2
tail -20 "$RUN_DIR/vllm.log" "$RUN_DIR/api.log" "$RUN_DIR/webui.log" >&2
exit 1
