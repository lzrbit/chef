#!/usr/bin/env bash
# Build S1 training, development and test groups from scratch.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
: "${CUDA_VISIBLE_DEVICES:?run on a card (CUDA_VISIBLE_DEVICES)}"
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-$CUDA_VISIBLE_DEVICES} OMP_NUM_THREADS=4
one() {  # suite task group offset
  local suite=$1 task=$2 group=$3 off=$4
  if python scripts/pilot/usable_seeds.py --exists "${suite}_wide_${group}" "$task"; then
    echo "$(date +%T) ${suite}_wide_${group} task $task exists; verifying only"
  else
    echo "$(date +%T) generating ${suite}_wide_${group} task $task (seeds $off-$((off + 49)))"
    python scripts/pilot/make_wide_states.py --suite "$suite" --task "$task" --widen 0.08 --group "$group" --seed-offset "$off"
  fi
  python scripts/pilot/make_wide_states.py --suite "$suite" --task "$task" --group "$group" --verify
  python scripts/pilot/usable_seeds.py --check "${suite}_wide_${group}" "$task"
  echo "$(date +%T) ${suite}_wide_${group} task $task: $(python scripts/pilot/usable_seeds.py "${suite}_wide_${group}" "$task" | wc -w) usable"
}
for st in libero_spatial_swap:7 libero_goal_swap:4 libero_object_swap:2; do
  for g in train0:1000 train1:1050 train2:1100 dev:1150 test0:1200 test1:1250 test2:1300 itest4:1700 itest5:1750; do
    one "${st%%:*}" "${st##*:}" "${g%%:*}" "${g##*:}"
  done
done
echo "ALL DONE"
