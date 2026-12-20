#!/usr/bin/env bash
# Run one stage on one reserved GPU after completing docs/TRAINING.md.
# Default behavior uses archived proposals and nominations. Pass --live-model
# on every stage of a fresh study for new LLM calls.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
[[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]] || { echo "Set CUDA_VISIBLE_DEVICES to one device index"; exit 2; }
[[ "$DATA_ROOT" =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo "Use a simple absolute DATA_ROOT"; exit 2; }
stage=${1:-}
case "$stage" in setup|round1|round2|final) shift ;; *) echo "Expected setup, round1, round2 or final"; exit 2 ;; esac
if [[ $# -ne 0 && ( $# -ne 2 || "$1" != --live-model ) ]]; then echo "Optional arguments are --live-model MODEL"; exit 2; fi
export JL2=${JL2:-1}
p="$DATA_ROOT/outputs/pilot"
jl=$p/jloop
if [[ $JL2 == 1 ]]; then
  tags=(b1 b2 b3 q1 q2 q3)
  final=$p/jl2_full
  baselines=$jl/jobs_baselines2.txt
elif [[ $JL2 == 0 ]]; then
  tags=(a1 a2 a3 r1 r2 r3)
  final=$p/jloop_full
  baselines=$jl/jobs_baselines.txt
else
  echo "Use JL2=1 or JL2=0"; exit 2
fi
server() { python scripts/jl/jl_server.py "$@"; }
probe() {
  bash scripts/cl/fm_probe.sh "$CUDA_VISIBLE_DEVICES" "$DATA_ROOT/outputs/logs/chef/$JL2/$stage" "$jl"
}
mkdir -p "$jl"
mode=recorded
if (( $# )); then mode=live-$2; fi
marker="$jl/driver_$JL2.txt"
if [[ -e "$marker" && "$(cat "$marker")" != "$mode" ]]; then
  echo "Use a new DATA_ROOT to change the proposal source"; exit 2
fi
printf '%s\n' "$mode" > "$marker"
if [[ "$stage" == setup ]]; then
  server setup
  for n in libero_spatial_swap_0 libero_object_swap_0 libero_goal_swap_1; do
    [[ -s "$final/plans/$n.final.json" ]] || { echo "Prepare the study test layouts first"; exit 2; }
  done
  bash -e "$jl/jobs_v044.txt"
  bash -e "$jl/jobs_seeded.txt"
  probe
  for t in "${tags[@]}"; do
    loop=$jl/loop_$t
    mkdir -p "$loop"
    server ledger "$loop" "$loop/ledger_r0.json"
  done
elif [[ "$stage" == round* ]]; then
  r=${stage#round}
  for t in "${tags[@]}"; do
    loop=$jl/loop_$t
    props="$loop/proposals_r$r.json"
    if [[ ! -s "$props" ]]; then
      if [[ "$mode" == recorded ]]; then
        cp "records/jloop/loop_$t/proposals_r$r.json" "$props"
      else
        python scripts/jl/jl_agent.py "$t" "$r" "$loop/ledger_r$((r-1)).json" "$props" "$@"
      fi
    fi
    server submit "$loop" "$r" "$props"
    bash -e "$loop/round$r.jobs"
  done
  probe
  for t in "${tags[@]}"; do
    loop=$jl/loop_$t
    server ledger "$loop" "$loop/ledger_r$r.json"
  done
else
  for t in "${tags[@]}"; do
    loop=$jl/loop_$t
    [[ -s "$loop/ledger_r2.json" ]] || { echo "Finish both rounds before final evaluation"; exit 2; }
    if [[ ! -s "$loop/final_choices.json" ]]; then
      if [[ "$mode" == recorded ]]; then
        cp "records/jloop/loop_$t/final_choices.json" "$loop/final_choices.json"
      else
        python scripts/jl/jl_agent.py "$t" final "$loop/ledger_r2.json" "$loop/final_choices.json" "$@"
      fi
    fi
    server final "$loop" "$t"
  done
  bash -e "$baselines"
  for t in "${tags[@]}"; do
    bash -e "$final/jobs_final.$t.txt"
  done
  echo "Evaluation finished. The test layouts remain sealed in $final."
fi
