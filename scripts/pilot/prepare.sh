#!/usr/bin/env bash
# One stage at a time, on one explicitly selected GPU. See docs/TRAINING.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
P="$DATA_ROOT/outputs/pilot"
V="$DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044"
POOL="$DATA_ROOT/datasets/pilot/self_rollouts_v044"
case "${1:-}" in
  init)
    python scripts/pilot/round3.py init ;;
  layouts)
    ITEST_GROUPS="train0:1000 train1:1050 train2:1100 dev:1150 test0:1200 test1:1250 test2:1300 itest2:1600 itest3:1650" bash scripts/cl/make_itest.sh
    bash scripts/supp/s1_layouts.sh
    for r in round3 supp_s1; do
      python scripts/pilot/round3.py plans --root "$P/$r"
    done ;;
  replay)
    : "${CUDA_VISIBLE_DEVICES:?select a GPU}"
    for s in libero_object libero_10; do
      python scripts/pilot/collect_self_rollouts.py --ckpt "$V" --suite "$s" --per-task 3 --max-tries 6 --out "$POOL"
    done ;;
  collect|datasets)
    for r in round3 supp_s1; do
      python scripts/pilot/round3.py "$1" --root "$P/$r"
      bash -e "$P/$r/jobs_$1.txt"
    done ;;
  *) echo "Usage: bash $0 init|layouts|replay|collect|datasets"; exit 2 ;;
esac
