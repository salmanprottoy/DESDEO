#!/bin/bash
# Run the XNIMBUS chat benchmark on Roihu and fetch its reports.
#
#   bash scripts/xnimbus_eval/roihu/benchmark.sh run [small|large|all]   # sync committed code, submit
#   bash scripts/xnimbus_eval/roihu/benchmark.sh run "name=repo name=repo"   # chosen models
#   bash scripts/xnimbus_eval/roihu/benchmark.sh status [job]            # queue and per-model progress
#   bash scripts/xnimbus_eval/roihu/benchmark.sh fetch <job>             # copy reports to results/roihu/<job>
#
# Reports count for the thesis only with "uncommitted changes: False", so `run` refuses uncommitted
# changes (override with ALLOW_DIRTY=1 for a pilot). REPETITIONS (default 3) and EXPLANATION_MODE
# (template or prose, default template), MODEL_REASONS (1: models write why-answers) and EVIDENCE_SCHEMA
# (default 1; 0 turns off the per-turn schema of allowed evidence ids and claim types) and REASON_SELECTION
# (1: models label each question first) and ABLATIONS (colon-separated G0..G4 list, e.g. G0:G1:G2:G3:G4)
# are passed through.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_account
cd "$REPO_DIR"
CODE_DIR=/projappl/$PROJECT/$ROIHU_USER/DESDEO
RESULTS=/scratch/$PROJECT/$ROIHU_USER/xnimbus-results

case "${1:-}" in
    run)
        set_or_models=${2:-small}
        if [[ -n "$(git status --porcelain --untracked-files=no)" && "${ALLOW_DIRTY:-0}" != 1 ]]; then
            echo "Uncommitted changes: commit first (or ALLOW_DIRTY=1 for a non-reportable pilot)." >&2
            exit 1
        fi
        if roihu "squeue -h -u $ROIHU_USER -n xnimbus-bench" | grep -q .; then
            echo "A benchmark job is still running; syncing now would change the commit its report names." >&2
            echo "Wait for it (benchmark.sh status) or cancel it (stop.sh --benchmarks)." >&2
            exit 1
        fi
        bash "$ROIHU_DIR/sync_code.sh"
        case "$set_or_models" in
            small|large|all) export_arg="ALL,MODEL_SET=$set_or_models" ;;
            *=*) export_arg="ALL,MODELS=$set_or_models" ;;
            *) echo "Use small, large, all or \"name=repo …\"" >&2; exit 2 ;;
        esac
        export_arg+=",REPETITIONS=${REPETITIONS:-3},EXPLANATION_MODE=${EXPLANATION_MODE:-template},MODEL_REASONS=${MODEL_REASONS:-0},REASON_SELECTION=${REASON_SELECTION:-0},INTENT_CHECK=${INTENT_CHECK:-0},EVIDENCE_SCHEMA=${EVIDENCE_SCHEMA:-1},BENCHMARK=${BENCHMARK:-},ABLATIONS=${ABLATIONS:-}"
        hours=6
        [[ "$set_or_models" == small ]] || hours=10
        job=$(roihu "cd $CODE_DIR && sbatch --parsable --account=$PROJECT --time=$hours:00:00 \
            --export='$export_arg' scripts/xnimbus_eval/roihu/run_benchmark.sbatch" | tail -1)
        echo "Submitted benchmark job $job ($set_or_models, ${EXPLANATION_MODE:-template} mode${ABLATIONS:+, ablations $ABLATIONS})."
        echo "  Progress: bash scripts/xnimbus_eval/roihu/benchmark.sh status $job"
        echo "  Reports:  bash scripts/xnimbus_eval/roihu/benchmark.sh fetch $job"
        ;;
    status)
        roihu "squeue -u $ROIHU_USER -n xnimbus-bench -o '%i %T %M %L %R'"
        if [[ -n "${2:-}" ]]; then
            roihu "grep -E '^== |server ready|did not start|benchmark failed|Results in' $CODE_DIR/xnimbus-bench-$2.out" || true
        fi
        ;;
    fetch)
        job=${2:?Usage: benchmark.sh fetch <job>}
        dest=scripts/xnimbus_eval/results/roihu
        mkdir -p "$dest"
        rsync -a --include='*/' --include='*.md' --include='*.json' --include='*.csv' --exclude='*' \
            "$ROIHU_USER@$HOST:$RESULTS/$job" "$dest/"
        for report in "$dest/$job"/*/*.md; do
            [[ -f "$report" ]] || continue
            model=$(basename "$(dirname "$report")")
            printf '%-24s %s\n' "$model" "$(grep -oE 'uncommitted changes: [A-Za-z]+|unsafe answer rate \| [0-9.]+' "$report" | tr '\n' ' ')"
        done
        echo "Reports in $dest/$job"
        ;;
    *)
        sed -n '2,10p' "$0" >&2
        exit 2
        ;;
esac
