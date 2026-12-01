#!/bin/bash
# Model x topic-set experiment: the AC pipeline with ONE model at every LLM stage, on the
# official topics (BITEM pool) and on the synthetic val250 topics (own-index pool).
#   usage: scripts/exp_run_models.sh <haiku|sonnet|opus> <official|synth>
# LLM calls go through the Claude Code CLI (scripts/exp_cli_shim); outputs and caches live under
# data/experiments/synth_models/ so nothing from the submitted or paper runs is touched.
# Stage 1.5 uses the cross-encoder refinement (algo ce) for every model; the submitted runs used
# the LLM refinement, which costs ~50 calls per topic. On the official topics Stage 1 is the
# saved May output for that model (same prompt, pool and model).
set -euo pipefail
cd "$(dirname "$0")/.."

M=$1; SET=$2
case $M in
  haiku)  MODEL=claude-haiku-4-5;  S1_OFFICIAL=data/processed/ac_stage1_bitem_only_all_haiku.json ;;
  sonnet) MODEL=claude-sonnet-4-6; S1_OFFICIAL=data/processed/ac_stage1_bitem_only.json ;;
  opus)   MODEL=claude-opus-4-7;   S1_OFFICIAL=data/processed/ac_stage1_bitem_only_opus.json ;;
  *) echo "model?"; exit 1 ;;
esac
D=data/experiments/synth_models; T=${SET}_${M}; C=$D/cache/$T
mkdir -p $D/cache $C
export PYTHONPATH=scripts/exp_cli_shim EXP_CLI_LOG=$D/cli_calls_${T}.jsonl
PY=".venv/bin/python"

if [ "$SET" = official ]; then
  POOL=data/processed/ac_pool_bitem_only.json; TOPICS=data/raw/r2c2topics.txt; S1=$S1_OFFICIAL
else
  POOL=$D/ac_pool_val250.json; TOPICS=data/synthetic_val/synthetic_topics_val250.json; S1=$D/stage1_$T.json
  $PY scripts/ac_stage1_candidate.py --pool $POOL --topics $TOPICS --model $MODEL \
      --output $S1 --cache $C/stage1.json 2>&1 | tail -2
fi
$PY scripts/ac_stage15_refine.py --pool $POOL --stage1 $S1 --topics $TOPICS --algo ce --top-k 30 \
    --ce-cache $C/ce.pkl --output $D/pool_refined_$T.json 2>&1 | tail -2
$PY scripts/ac_stage2_nuggets.py --pool $D/pool_refined_$T.json --stage1 $S1 --topics $TOPICS \
    --model $MODEL --cache $C/stage2.json --output $D/stage2_$T.json 2>&1 | tail -2
$PY scripts/ac_stage3_filter.py --stage2 $D/stage2_$T.json --model $MODEL --cache $C/stage3.json \
    --output $D/stage3_$T.json 2>&1 | tail -2
$PY scripts/ac_stage4_verify.py --stage3 $D/stage3_$T.json --topics $TOPICS --model $MODEL --match-model $MODEL \
    --cache-verify $C/stage4_verify.json --cache-match $C/stage4_match.json --output $D/stage4_$T.json 2>&1 | tail -2
$PY scripts/ac_stage5_calibrate.py --stage4 $D/stage4_$T.json --variant A --output $D/stage5_$T.json 2>&1 | tail -2

if [ "$SET" = official ]; then
  $PY scripts/ac_stage6_format.py --stage5 $D/stage5_$T.json --output $D/run_$T.txt 2>&1 | tail -2
  EXP_CLI_LOG=$D/cli_calls_judge_$T.jsonl $PY scripts/ac_eval.py --ac-run $D/run_$T.txt \
      --cache-dir $C/eval --output $D/eval_$T.json 2>&1 | grep -E "Accuracy|R_O|R_U|HMR|N questions" || true
else
  EXP_CLI_LOG=$D/cli_calls_judge_$T.jsonl $PY scripts/exp_judge_synth.py --stage5 $D/stage5_$T.json \
      --cache $C/judge.json --output $D/eval_$T.json
fi
echo "DONE $T"
