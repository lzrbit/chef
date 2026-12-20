#!/usr/bin/env bash
# One adapter of the merged loop (11-19, the initial protocol) on the card the launcher hands out, then its evaluation
# plan (screen.py --plan; sealed groups write under eval/NAME/sealed), 3 processes on that card.
#   train:  STEPS=N LR=x bash scripts/jl/arm_job_combo.sh ROOT NAME ARM SEED train LEARNER_JSON PLAN DATASET
#   scale:  bash scripts/jl/arm_job_combo.sh ROOT NAME ARM SEED scale BASE_ARM ALPHA PLAN
#   v044:   bash scripts/jl/arm_job_combo.sh ROOT NAME v044 - v044 PLAN
# train: cl.combo through scripts/agent/train_cfg.sh (LoRA r 32, warm-up 50, cosine to 1e-5, batch 16; LR and STEPS as
# given) on DATASET, which must be of the program LEARNER_JSON names. scale: RETAIN's lora_B x ALPHA of
# ROOT/train/NAME_BASEARM_sSEED (waits up to 12 h for its done marker; scale_adapter.py), no training. v044: the base
# model on PLAN (its done marker NAME_v044 is skipped by the FM probe). Rules as arm_job_cl.sh: a lock directory makes
# each adapter run once; a failure releases it and moves an unfinished run aside; an adapter left by an earlier try
# is evaluated, not trained again, after its manifest is checked; success writes ROOT/done/NAME_ARM_sSEED.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
R=$1 NAME=$2 ARM=$3 SEED=$4 MODE=$5
shift 5
V044=$DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044
if [ "$MODE" = v044 ]; then TAG=v044; else TAG=${ARM}_s${SEED}; fi
LOG=$DATA_ROOT/outputs/logs/jl/$(basename "$R")
LOCK=$R/locks/${NAME}_${TAG}
DONE=$R/done/${NAME}_${TAG}
RUN=$R/train/${NAME}_${TAG}
ADAPTER=$RUN/checkpoints/last/pretrained_model
mkdir -p "$LOG" "$R/locks" "$R/done" "$R/eval/$NAME"
if [ -e "$DONE" ]; then echo "$NAME $TAG already done"; exit 0; fi
if ! mkdir "$LOCK" 2>/dev/null; then echo "$NAME $TAG is taken by another queue; skipping"; exit 0; fi
release() {
  if [ ! -e "$DONE" ]; then
    rmdir "$LOCK" 2>/dev/null || true
    if [ "$MODE" != v044 ] && [ -d "$RUN" ] && [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then mv "$RUN" "$RUN.failed.$(date +%s)"; fi
    echo "$NAME $TAG FAILED"
  fi
}
trap release EXIT

case "$MODE" in
  train)
    LEARNER=$1 PLAN=$2 DATA=$3
    : "${STEPS:?STEPS=<training steps>}" "${LR:?LR=<learning rate>}"
    python3 - "$DATA/pilot_summary.json" "$LEARNER" "$STEPS" "$SEED" "$ADAPTER" <<'EOF'
import json, sys
from pathlib import Path
summary, spec, steps, seed, adapter = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
s = json.load(open(summary))
if not s.get("obtainable", True):
    sys.exit(f"{summary}: not obtainable: no adapter is trained on it")
if spec.get("program") is not None and s.get("arm") not in (spec["program"], None) and not str(s.get("arm", "")).startswith(spec["program"]):
    sys.exit(f"{summary}: arm {s.get('arm')}, but the learner names the program {spec['program']}")
if (adapter / "adapter_model.safetensors").exists():
    m = json.loads((adapter / "aprpt_adapter.json").read_text())
    want = {"learner": spec["learner"], "steps": steps, "seed": seed}
    got = {k: m.get(k) for k in want}
    if got != want or any(m["learner_cfg"].get(k) != v for k, v in (spec.get("cfg") or {}).items()):
        sys.exit(f"{adapter} exists from another job: {got} {m['learner_cfg']}, this one wants {want} {spec.get('cfg')}")
    print(f"{adapter}: trained by an earlier try, evaluating it")
EOF
    if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
      [ -d "$RUN" ] && mv "$RUN" "$RUN.failed.$(date +%s)"  # lerobot-train refuses an existing output dir
      echo "$NAME $TAG: $STEPS steps, lr $LR, learner $LEARNER, on $DATA"
      APRPT_LEARNER="$LEARNER" LR="$LR" bash scripts/agent/train_cfg.sh "$DATA" "$RUN" "$STEPS" "$SEED"
    fi
    ;;
  scale)
    BASE_ARM=$1 ALPHA=$2 PLAN=$3
    SRC=$R/train/${NAME}_${BASE_ARM}_s${SEED}
    for i in $(seq 1440); do [ -e "$R/done/${NAME}_${BASE_ARM}_s${SEED}" ] && break; sleep 30; done
    [ -e "$R/done/${NAME}_${BASE_ARM}_s${SEED}" ] || { echo "base $NAME ${BASE_ARM}_s${SEED} never finished"; exit 1; }
    if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
      [ -d "$RUN" ] && mv "$RUN" "$RUN.failed.$(date +%s)"
      python scripts/learners/scale_adapter.py --src "$SRC" --dst "$RUN" --alpha "$ALPHA"
    fi
    ;;
  v044)
    PLAN=$1
    ;;
  *) echo "mode $MODE: train, scale or v044"; exit 2 ;;
esac
if [ "$MODE" = v044 ]; then
  bash scripts/pilot/run_parallel.sh 0 "${EVAL_PER_GPU:-3}" "$LOG/eval_${NAME}_${TAG}" python scripts/pilot/screen.py --ckpt "$V044" \
    --tag "$TAG" --plan "$PLAN" --out "$R/eval/$NAME"
else
  bash scripts/pilot/run_parallel.sh 0 "${EVAL_PER_GPU:-3}" "$LOG/eval_${NAME}_${TAG}" python scripts/pilot/screen.py --ckpt "$V044" \
    --adapter "$ADAPTER" --tag "$TAG" --plan "$PLAN" --out "$R/eval/$NAME"
fi
touch "$DONE"
echo "$NAME $TAG done"
