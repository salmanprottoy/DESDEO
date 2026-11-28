#!/bin/bash
# One-time setup for running the XNIMBUS grounded-chat benchmark on CSC Roihu.
# Run on a Roihu-GPU login node after unpacking the DESDEO code into $CODE_DIR:
#
#   export PROJECT=project_<number>
#   bash $CODE_DIR/scripts/xnimbus_eval/roihu/setup.sh
#
# 1. installs uv (user space) and the benchmark's Python environment into the code directory;
# 2. downloads the open-weight models into the project's scratch Hugging Face cache.
# Model weights are public, ungated downloads. No API keys are needed or used.
set -euo pipefail

: "${PROJECT:?Set PROJECT first, for example: export PROJECT=project_2001234}"
CODE_DIR=${CODE_DIR:-/projappl/$PROJECT/$USER/DESDEO}
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$PROJECT/$USER}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf-cache}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH_DIR/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/projappl/$PROJECT/$USER/uv-python}

# Same list as run_benchmark.sbatch: <served name>=<Hugging Face repository>.
MODELS=${MODELS:-"qwen3.5-9b=Qwen/Qwen3.5-9B gemma4-12b=google/gemma-4-12B-it ministral-3-8b=mistralai/Ministral-3-8B-Instruct-2512 llama3.1-8b=unsloth/Llama-3.1-8B-Instruct"}

if [[ ! -f "$CODE_DIR/pyproject.toml" ]]; then
    echo "DESDEO code not found in $CODE_DIR. Unpack it there or set CODE_DIR." >&2
    exit 1
fi
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"

echo "== 1/2 Python environment for the benchmark client"
UV_BIN_DIR=${UV_BIN_DIR:-$HOME/.local/bin}
export PATH="$UV_BIN_DIR:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    # Pin the install directory: on Roihu the installer's default resolves to ~/.local/share/bin.
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UV_BIN_DIR" UV_NO_MODIFY_PATH=1 sh
fi
cd "$CODE_DIR"
# coco-experiment has no ARM wheel and is not used by the chat benchmark. tsp-solver is a pure-Python
# sdist that builds on ARM, and desdeo.api.models imports it (via desdeo.tools.score_bands).
uv sync --frozen --no-dev --no-install-package coco-experiment
.venv/bin/python -c "import desdeo.api.evaluation, desdeo.api.llm_config; print('benchmark client OK')"

echo "== 2/2 Model weights into $HF_HOME"
module purge
module load python-vllm/0.29.0
for entry in $MODELS; do
    repo=${entry#*=}
    echo "-- $repo"
    python - "$repo" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    sys.argv[1],
    # Hugging Face-format weights only; skip duplicate original/consolidated checkpoints.
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt", "tokenizer*"],
    ignore_patterns=["original/*", "consolidated*"],
)
PY
done
du -sh "$HF_HOME"

# gpt-oss: vLLM's Harmony tokenizer loads these OpenAI vocab files at the first request. Inside the
# job it cannot fetch them ("failed to download or load vocab file", HTTP 500 for most requests), so
# keep checked copies on scratch; vllm_common.sh points TIKTOKEN_ENCODINGS_BASE at them.
vocab_dir=$SCRATCH_DIR/tiktoken
mkdir -p "$vocab_dir"
# Hashes as pinned in openai_harmony (src/tiktoken_ext/public_encodings.rs).
for pair in o200k_base:446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d \
    cl100k_base:223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7; do
    file=$vocab_dir/${pair%%:*}.tiktoken
    [[ -s "$file" ]] || curl -sSfL -o "$file" "https://openaipublic.blob.core.windows.net/encodings/${pair%%:*}.tiktoken"
    echo "${pair#*:}  $file" | sha256sum -c -
done
echo "Setup finished. Submit the benchmark with run_benchmark.sbatch."
