#!/usr/bin/env bash
# Shard a command over the explicitly selected CUDA_VISIBLE_DEVICES.
# bash scripts/pilot/run_parallel.sh 0 PER_GPU LOG_PREFIX python scripts/pilot/screen.py ...
set -uo pipefail
cd "$(dirname "$0")/../.."
source env.sh
NGPUS=$1 PER_GPU=$2 LOG=$3
shift 3
[ "$NGPUS" = 0 ] || { echo "Use 0 and select GPUs via CUDA_VISIBLE_DEVICES"; exit 2; }
: "${CUDA_VISIBLE_DEVICES:?select at least one GPU}"
[[ "$PER_GPU" =~ ^[1-9][0-9]*$ ]] || { echo "PER_GPU must be positive"; exit 2; }
# torch / OpenMP default to one thread per core (96): many processes then thrash the CPU and an episode takes 3x longer
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
N=$(( ${#GPUS[@]} * PER_GPU ))
mkdir -p "$(dirname "$LOG")"
PIDS=()
for i in $(seq 0 $(( N - 1 ))); do
  g=${GPUS[$(( i % ${#GPUS[@]} ))]}
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g "$@" --shard "$i/$N" > "$LOG.$i.log" 2>&1 &
  PIDS+=($!)
done
FAILED=0
for i in "${!PIDS[@]}"; do  # a crashed shard must fail the job, not pass as a shorter evaluation
  wait "${PIDS[$i]}" || { echo "shard $i failed: $LOG.$i.log"; FAILED=1; }
done
echo "$(date '+%F %T') all $N shards finished (failed: $FAILED): $*"
exit $FAILED
