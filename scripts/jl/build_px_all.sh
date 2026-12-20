#!/usr/bin/env bash
# jl2 ablation "px" (the main protocol amendment 2): build_px.py for every task and every data option (p, rep20, mixF),
# so the datasets exist whichever config b1-b3 choose. CPU only; skips datasets already built.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
JL2=1 python3 - <<'PY' | while read -r n base out ext; do
import sys; sys.path[:0] = ["scripts/jl", "scripts/cl", "scripts/pilot"]
import jl_server as J
_, prim, _ = J.setup()
for n in J.KEPT:
    for d in ("p", "rep20", "mixF"):
        print(n, J.dataset(n, prim[n], d), J.px_dir(n, d), J.EXT / n / "ext_takeover")
PY
  if [ -e "$out/pilot_summary.json" ]; then echo "$out: built"; continue; fi
  mkdir -p "$(dirname "$out")"
  python3 scripts/jl/build_px.py --base "$base" --ext "$ext" --out "$out" | tail -1
done
