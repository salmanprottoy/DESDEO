#!/bin/bash
# Serve one model with vLLM on a Roihu GPU node for the live XNIMBUS chat, reached from a laptop
# through an SSH tunnel. Normally started by demo_start.sh; by hand:
#
#   sbatch --account=$PROJECT --export=ALL,MODEL=qwen3.5-9b=Qwen/Qwen3.5-9B scripts/xnimbus_eval/roihu/serve_chat.sbatch
#
# The node is reachable by other cluster users, so the server requires the API key stored in
# $KEY_FILE (mode 600, written by demo_start.sh). The log prints "ENDPOINT <node>:<port>" first.
#SBATCH --job-name=xnimbus-chat
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=xnimbus-chat-%j.out
set -euo pipefail

PROJECT=${PROJECT:-$SLURM_JOB_ACCOUNT}
CODE_DIR=${CODE_DIR:-/projappl/$PROJECT/$USER/DESDEO}
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$PROJECT/$USER}
KEY_FILE=${KEY_FILE:-$HOME/.xnimbus-chat-key}
# <served name>=<Hugging Face repository>; the served name keeps the family prefix the client keys on.
MODEL=${MODEL:-qwen3.5-9b=Qwen/Qwen3.5-9B}
name=${MODEL%%=*}
repo=${MODEL#*=}
PORT=$((20000 + SLURM_JOB_ID % 20000))

if [[ ! -s "$KEY_FILE" ]]; then
    echo "API key file $KEY_FILE is missing; start the demo with demo_start.sh" >&2
    exit 1
fi
VLLM_API_KEY=$(<"$KEY_FILE")
export VLLM_API_KEY

# shellcheck source=vllm_common.sh
source "$CODE_DIR/scripts/xnimbus_eval/roihu/vllm_common.sh"
load_vllm_module
export HF_HOME=$SCRATCH_DIR/hf-cache HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torch-cache
snapshot=$(snapshot_path "$HF_HOME" "$repo")

echo "ENDPOINT $(hostname):$PORT"
echo "MODEL $name $snapshot"

# shellcheck disable=SC2046  # model_args intentionally splits into separate arguments
exec apptainer exec --bind="$(csc-common-bind)" "$SIF" vllm serve "$snapshot" \
    --served-model-name "$name" \
    --host 0.0.0.0 --port "$PORT" \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --generation-config vllm \
    $(model_args "$name")
