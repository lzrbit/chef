#!/usr/bin/env bash
# Prepare a private copy of the simulator assets in this data root.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
SRC="${1:?provide the unmodified LIBERO assets directory}"
[ -d "$SRC" ] || { echo "No assets at $SRC"; exit 1; }
DST="$DATA_ROOT/cache/libero/assets"
PKG="$(python -c 'import importlib.util; print(importlib.util.find_spec("libero").submodule_search_locations[0])')/libero"

mkdir -p "$LIBERO_CONFIG_PATH" "$(dirname "$DST")"
[ -d "$DST" ] || cp -r "$SRC" "$DST"
if [ -e "$PKG/assets" ] || [ -L "$PKG/assets" ]; then
  [[ "$PKG/assets" -ef "$DST" ]] || { echo "A different asset directory exists at $PKG/assets. Use a fresh virtual environment."; exit 1; }
else
  ln -s "$DST" "$PKG/assets"
fi
# MuJoCo 3 renders opaque RGBA textures darker than the MuJoCo the LIBERO demos were rendered with
python scripts/setup/fix_rgba_textures.py "$DST"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $PKG
bddl_files: $PKG/bddl_files
init_states: $PKG/init_files
datasets: $DATA_ROOT/datasets/libero_hdf5
assets: $DST
EOF

python -c "
from libero.libero import benchmark, get_libero_path
suite = benchmark.get_benchmark_dict()['libero_spatial']()
print('libero_spatial:', suite.n_tasks, 'tasks | task 0:', suite.get_task(0).language)
print('assets:', get_libero_path('assets'))"
