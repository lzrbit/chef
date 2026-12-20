#!/usr/bin/env bash
# S2 of the supplementary protocol: one stage of a task sequence, on the card the launcher hands out.
#   STEPS=N LR=x [ALPHA=a] bash scripts/supp/seq_job.sh ROOT SEQ STAGE TASK SEED LEARNER_JSON DATASET PLAN BASE [MERGE_OUT]
# SEQ names the sequence without its seed (e.g. A_full: order A, arm full; its eval subdir, so stats3 sees the seeds
# of one arm SEQ_k<STAGE> together), STAGE is 1, 2 or 3, TASK the stage's task (only recorded).
# BASE: v044, or the previous stage's merged checkpoint; the job waits for its aprpt_merge.json (up to 24 h).
# Trains a fresh LoRA on DATASET from BASE (train_cfg.sh: so the KL reference, adapter disabled, is BASE), scales
# lora_B by ALPHA when ALPHA < 1 (scale_adapter.py; RETAIN relative to BASE), evaluates BASE + adapter on PLAN (every
# task seen so far and the retention tiers; sealed groups write under eval/SEQ/sealed) with tag SEQ_k<STAGE>_s<SEED>,
# merges the adapter into MERGE_OUT when one is given (merge_adapter.py, CPU), then writes ROOT/done/SEQ_k<STAGE>_s<SEED>.
# As arm_job_combo.sh: a lock directory makes each stage run once; a failure releases it and moves an unfinished
# training run aside; an adapter left by an earlier try is evaluated, not trained again; a merge is built in
# MERGE_OUT.tmp and renamed, so a MERGE_OUT that exists is complete.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
R=$1 SEQ=$2 STAGE=$3 TASK=$4 SEED=$5 LEARNER=$6 DATA=$7 PLAN=$8 BASE=$9 MERGE_OUT=${10:-}
: "${STEPS:?STEPS=<training steps>}" "${LR:?LR=<learning rate>}"
ALPHA=${ALPHA:-1}
V044=$DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044
NAME=${SEQ}_k${STAGE}
TAG=${NAME}_s${SEED}
LOG=$DATA_ROOT/outputs/logs/supp/$(basename "$R")
LOCK=$R/locks/$TAG DONE=$R/done/$TAG
RUN=$R/train/$TAG
mkdir -p "$LOG" "$R/locks" "$R/done" "$R/eval/$SEQ" "$R/train"
if [ -e "$DONE" ]; then echo "$TAG already done"; exit 0; fi
if ! mkdir "$LOCK" 2>/dev/null; then echo "$TAG is taken by another queue; skipping"; exit 0; fi
release() {
  if [ ! -e "$DONE" ]; then
    rmdir "$LOCK" 2>/dev/null || true
    if [ -d "$RUN" ] && [ ! -f "$RUN/checkpoints/last/pretrained_model/adapter_model.safetensors" ]; then mv "$RUN" "$RUN.failed.$(date +%s)"; fi
    echo "$TAG FAILED"
  fi
}
trap release EXIT

if [ "$BASE" != "$V044" ]; then
  for i in $(seq 2880); do [ -e "$BASE/aprpt_merge.json" ] && break; sleep 30; done
  [ -e "$BASE/aprpt_merge.json" ] || { echo "base $BASE never finished"; exit 1; }
fi
echo "$NAME ($TASK): $STEPS steps, lr $LR, alpha $ALPHA, learner $LEARNER, on $DATA, from $BASE"
if [ ! -f "$RUN/checkpoints/last/pretrained_model/adapter_model.safetensors" ]; then
  [ -d "$RUN" ] && mv "$RUN" "$RUN.failed.$(date +%s)"
  APRPT_LEARNER="$LEARNER" LR="$LR" bash scripts/agent/train_cfg.sh "$DATA" "$RUN" "$STEPS" "$SEED" "$BASE"
else
  echo "$RUN: trained by an earlier try, evaluating it"
fi
ADAPTER=$RUN/checkpoints/last/pretrained_model
if [ "$ALPHA" != 1 ]; then
  SCALED=$R/train/${NAME}a_s${SEED}
  [ -f "$SCALED/checkpoints/last/pretrained_model/adapter_model.safetensors" ] || {
    if [ -d "$SCALED" ]; then mv "$SCALED" "$SCALED.failed.$(date +%s)"; fi
    python scripts/learners/scale_adapter.py --src "$RUN" --dst "$SCALED" --alpha "$ALPHA"; }
  ADAPTER=$SCALED/checkpoints/last/pretrained_model
fi
bash scripts/pilot/run_parallel.sh 0 "${EVAL_PER_GPU:-3}" "$LOG/eval_${TAG}" python scripts/pilot/screen.py --ckpt "$BASE" \
  --adapter "$ADAPTER" --tag "$TAG" --plan "$PLAN" --out "$R/eval/$SEQ"
if [ -n "$MERGE_OUT" ] && [ ! -e "$MERGE_OUT/aprpt_merge.json" ]; then
  CUDA_VISIBLE_DEVICES= python scripts/learners/merge_adapter.py --adapter "$ADAPTER" --base "$BASE" --out "$MERGE_OUT"
fi
touch "$DONE"
echo "$TAG done"
