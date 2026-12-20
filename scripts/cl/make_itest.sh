#!/usr/bin/env bash
# Build the study test groups. Override ITEST_GROUPS to reproduce the initial study.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
: "${CUDA_VISIBLE_DEVICES:?select a CUDA device}"
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-$CUDA_VISIBLE_DEVICES} OMP_NUM_THREADS=4
for st in libero_spatial_swap:0 libero_goal_swap:1 libero_object_swap:0; do
  suite=${st%%:*} task=${st##*:}
  for g in ${ITEST_GROUPS:-itest2:1600 itest3:1650}; do
    group=${g%%:*} off=${g##*:}
    if python scripts/pilot/usable_seeds.py --exists "${suite}_wide_${group}" "$task"; then
      echo "$(date +%T) ${suite}_wide_${group} task $task exists; verifying only"
    else
      echo "$(date +%T) generating ${suite}_wide_${group} task $task (seeds $off-$((off + 49)))"
      python scripts/pilot/make_wide_states.py --suite "$suite" --task "$task" --widen 0.08 --group "$group" --seed-offset "$off"
    fi
    python scripts/pilot/make_wide_states.py --suite "$suite" --task "$task" --group "$group" --verify
    python scripts/pilot/usable_seeds.py --check "${suite}_wide_${group}" "$task"
    echo "$(date +%T) ${suite}_wide_${group}: $(python scripts/pilot/usable_seeds.py "${suite}_wide_${group}" "$task" | wc -w) usable"
  done
done
echo "ALL DONE"
