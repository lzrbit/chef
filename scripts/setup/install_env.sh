#!/usr/bin/env bash
# Create a separate Linux/CUDA environment, using the study's local EGL shim.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
mkdir -p "$DATA_ROOT/cache"
OVERRIDES="$DATA_ROOT/cache/chef-overrides.txt"
sed "s#@REPO@#$PWD#" scripts/setup/overrides.txt > "$OVERRIDES"
uv pip install --python .venv/bin/python --torch-backend cu128 --overrides "$OVERRIDES" -e '.[training,test]'
.venv/bin/python -c 'import torch, lerobot; print("torch", torch.__version__, "cuda", torch.version.cuda, "lerobot", lerobot.__version__)'
