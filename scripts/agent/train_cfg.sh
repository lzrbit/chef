#!/usr/bin/env bash
# Train a CHEF adapter with the LeRobot hook. For example,
# APRPT_LEARNER='{"learner":"cl.combo","cfg":{"lam":1}}' bash scripts/agent/train_cfg.sh DATA OUT STEPS SEED [BASE]
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
: "${APRPT_LEARNER:?set APRPT_LEARNER, e.g. APRPT_LEARNER='{\"learner\": \"sft\"}'}"
DATA=$1 OUT=$2 STEPS=${3:-1000} SEED=${4:-1000} BASE=${5:-$DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044}
LR=${LR:-1e-4} LORA_R=${LORA_R:-32} LORA_ALPHA=${LORA_ALPHA:-$LORA_R} WARMUP=${WARMUP:-50} DECAY_LR=${DECAY_LR:-1e-5} BATCH=${BATCH:-16}
DECAY_STEPS=${DECAY_STEPS:-$STEPS} SAVE_STEPS=${SAVE_STEPS:-$STEPS}
python - "$LR" "$LORA_R" "$LORA_ALPHA" "$WARMUP" "$DECAY_LR" "$BATCH" "$STEPS" "$DECAY_STEPS" <<'EOF'
import math, sys
lr, r, alpha, warmup, decay_lr, batch, steps, decay_steps = sys.argv[1:9]
lr, decay_lr = float(lr), float(decay_lr)
assert 1e-6 <= lr <= 1e-3 and math.isfinite(lr), f"LR out of range: {lr}"
assert int(r) in (8, 16, 32, 64) and int(alpha) > 0, f"LORA_R/ALPHA: {r}/{alpha}"
assert 0 <= int(warmup) < int(steps) and 0 < decay_lr <= lr and int(batch) in (8, 16), (warmup, decay_lr, batch)
assert int(decay_steps) >= int(steps) > 0, f"DECAY_STEPS {decay_steps} must be >= STEPS {steps}"
EOF
SAVE_FREQ=$(python scripts/agent/prune_ckpts.py "$OUT" "$STEPS" "$SAVE_STEPS" --freq-only) || { echo "bad SAVE_STEPS=$SAVE_STEPS"; exit 1; }
TARGETS='(.*\.gemma_expert\..*\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))'
ADAPTER="$OUT/checkpoints/last/pretrained_model"
FINAL_CKPT="$OUT/checkpoints/$(printf %06d "$STEPS")/pretrained_model"  # the step-STEPS checkpoint, not "last" (which appears at the first save)
echo "learner: $APRPT_LEARNER"
echo "hyperparameters: lr=$LR lora_r=$LORA_R lora_alpha=$LORA_ALPHA warmup=$WARMUP decay_lr=$DECAY_LR batch=$BATCH steps=$STEPS seed=$SEED decay_steps=$DECAY_STEPS save_steps=$SAVE_STEPS (save_freq=$SAVE_FREQ)"
python -m aprpt.learners.lerobot_hook \
  --policy.path="$BASE" --policy.compile_model=false --policy.gradient_checkpointing=true --policy.push_to_hub=false \
  --policy.optimizer_lr="$LR" --policy.scheduler_warmup_steps="$WARMUP" --policy.scheduler_decay_steps="$DECAY_STEPS" \
  --policy.scheduler_decay_lr="$DECAY_LR" \
  --dataset.repo_id="local/$(basename "$DATA")" --dataset.root="$DATA" \
  --peft.method_type=LORA --peft.r="$LORA_R" --peft.lora_alpha="$LORA_ALPHA" --peft.target_modules="$TARGETS" \
  --batch_size="$BATCH" --steps="$STEPS" --log_freq=50 --save_freq="$SAVE_FREQ" --num_workers=4 --seed="$SEED" \
  --output_dir="$OUT" --job_name="$(basename "$OUT")"
python - "$BASE" "$ADAPTER" <<'EOF'
import sys
from pathlib import Path
from safetensors.numpy import load_file
base, adapter = map(Path, sys.argv[1:3])
for kind in ("preprocessor", "postprocessor"):
    (b,) = base.glob(f"policy_{kind}_step_*normalizer_processor.safetensors")
    (a,) = adapter.glob(f"policy_{kind}_step_*normalizer_processor.safetensors")
    bs, as_ = load_file(str(b)), load_file(str(a))
    bad = [k for k in bs if k.split(".")[-1] in ("mean", "std") and (k not in as_ or not (bs[k] == as_[k]).all())]
    if bad:
        sys.exit(f"normalization statistics differ from the base checkpoint: {bad}")
print("normalization statistics: identical to", base.name)
EOF
[ -f "$ADAPTER/aprpt_adapter.json" ] || { echo "no aprpt_adapter.json next to the adapter $ADAPTER"; exit 1; }
# keep exactly SAVE_STEPS (intermediates without training_state), check last -> step STEPS and every kept manifest, write hyperparameters
HP=$(python - "$LR" "$LORA_R" "$LORA_ALPHA" "$WARMUP" "$DECAY_LR" "$BATCH" "$SEED" "$DECAY_STEPS" "$SAVE_STEPS" <<'EOF'
import json, sys
print(json.dumps({"lr": float(sys.argv[1]), "lora_r": int(sys.argv[2]), "lora_alpha": int(sys.argv[3]), "warmup": int(sys.argv[4]), "decay_lr": float(sys.argv[5]),
                  "batch": int(sys.argv[6]), "seed": int(sys.argv[7]), "decay_steps": int(sys.argv[8]), "save_steps": [int(x) for x in sys.argv[9].split(",")],
                  "script": "scripts/agent/train_cfg.sh"}))
EOF
)
python scripts/agent/prune_ckpts.py "$OUT" "$STEPS" "$SAVE_STEPS" --hp "$HP" || { echo "checkpoint pruning / verification failed"; exit 1; }
echo "adapter: $ADAPTER"
