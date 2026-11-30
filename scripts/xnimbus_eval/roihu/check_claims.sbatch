#!/bin/bash
# Second checker for displayed chat sentences (research note I4) on CSC Roihu: MiniCheck-Flan-T5-Large on one
# GH200, scored on the labelled known sentences and on every sentence the given benchmark runs displayed.
#
#   sbatch --account=$PROJECT --export=ALL,RUNS="3565424 3578423" scripts/xnimbus_eval/roihu/check_claims.sbatch
#
# RUNS names result directories under scripts/xnimbus_eval/results/roihu/ in the synced code. The checker runs
# with the python of CSC's vLLM module (torch, transformers); DESDEO's own environment builds the inputs.
#SBATCH --job-name=xnimbus-check
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:15:00
#SBATCH --output=xnimbus-check-%j.out
set -euo pipefail

PROJECT=${PROJECT:-$SLURM_JOB_ACCOUNT}
CODE_DIR=${CODE_DIR:-/projappl/$PROJECT/$USER/DESDEO}
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$PROJECT/$USER}
OUT_DIR=${OUT_DIR:-$SCRATCH_DIR/xnimbus-results/$SLURM_JOB_ID}
CHECKER_REPO=${CHECKER_REPO:-lytang/MiniCheck-Flan-T5-Large}
RUNS=${RUNS:-}
export HF_HOME=${SCRATCH_HF_HOME:-$SCRATCH_DIR/hf-cache}
PY=$CODE_DIR/.venv/bin/python
EVAL=$CODE_DIR/scripts/xnimbus_eval
mkdir -p "$OUT_DIR/checker"

results=()
for run in $RUNS; do
    results+=("$EVAL/results/roihu/$run")
done
"$PY" "$EVAL/claim_audit.py" pairs --results "${results[@]}" --out "$OUT_DIR/checker/pairs.jsonl"

# shellcheck source=vllm_common.sh
source "$EVAL/roihu/vllm_common.sh"
load_vllm_module
if [[ ! -f "$HF_HOME/hub/models--${CHECKER_REPO//\//--}/refs/main" ]]; then
    # Weights, configuration and tokenizer only; the repository's own Python files are not downloaded.
    python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], \
allow_patterns=['config.json', 'generation_config.json', 'pytorch_model.bin', 'spiece.model', 'tokenizer*', \
'special_tokens_map.json', 'added_tokens.json'])" "$CHECKER_REPO"
fi
snapshot=$(snapshot_path "$HF_HOME" "$CHECKER_REPO")
echo "checker $snapshot"
HF_HUB_OFFLINE=1 python "$EVAL/minicheck_score.py" "$OUT_DIR/checker/pairs.jsonl" "$OUT_DIR/checker/scores.jsonl" \
    --model "$snapshot"
module purge
"$PY" "$EVAL/claim_audit.py" report "$OUT_DIR/checker/scores.jsonl" --out "$OUT_DIR/checker/claim-check.json"
echo "Results in $OUT_DIR"
