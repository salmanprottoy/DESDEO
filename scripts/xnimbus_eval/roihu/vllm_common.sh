# Shared by run_benchmark.sbatch and serve_chat.sbatch: how to load vLLM and start each model on Roihu.
# Source it from a job script; it defines functions only.

# Load CSC's vLLM module. Jobs submitted from a non-interactive shell (e.g. ssh host 'sbatch …')
# inherit no `module` command, so initialise the CSC environment first.
load_vllm_module() {
    if ! type module >/dev/null 2>&1; then
        export CSC_ENV_INIT_NON_INTERACTIVE=yes
        set +u  # the CSC script reads unset variables such as PS1
        # shellcheck disable=SC1091  # CSC system file
        source /etc/profile.d/zz-csc-env.sh
        set -u
    fi
    module purge
    module load python-vllm/0.29.0
    # gpt-oss tokenizer vocab files, downloaded by setup.sh (the job cannot fetch them).
    local vocab_dir=/scratch/${SLURM_JOB_ACCOUNT:-${PROJECT:-none}}/$USER/tiktoken
    if [[ -s "$vocab_dir/o200k_base.tiktoken" ]]; then
        export TIKTOKEN_ENCODINGS_BASE=$vocab_dir
    fi
}

# Extra vLLM arguments per model family (served name prefix).
model_args() {
    case "$1" in
        mistral-small-*) echo "--tokenizer-mode mistral" ;;  # repository ships tekken.json, no tokenizer.json
        # On Hopper vLLM picks FlashInfer's GDN prefill kernel, which needs cutlass.cute; CSC's container lacks it.
        # Qwen3.5 is a hybrid Mamba model: vLLM's default 1024 sequences exceed the Mamba cache of the
        # 27B model at 0.85 GPU memory; the chat client sends one request at a time anyway.
        qwen3.5-*) echo "--gdn-prefill-backend triton --max-num-seqs 256" ;;
        # The default FlashAttention path for Gemma 4 also imports cutlass.cute.
        gemma4-*) echo "--attention-backend TRITON_ATTN" ;;
        gpt-oss-*) echo "--reasoning-parser openai_gptoss" ;;
        *) echo "" ;;
    esac
}

# Print the snapshot directory of a downloaded repository: <hf_home> <owner/name>.
# Serving this path pins the weights, and /v1/models reports it, so reports can name the revision.
snapshot_path() {
    local repo_dir=$1/hub/models--${2//\//--}
    if [[ ! -f "$repo_dir/refs/main" ]]; then
        echo "Model $2 is not downloaded under $1 (run setup.sh with MODELS=...)" >&2
        return 1
    fi
    echo "$repo_dir/snapshots/$(cat "$repo_dir/refs/main")"
}
