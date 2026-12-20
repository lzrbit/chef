#!/usr/bin/env bash
# bash scripts/cl/fm_probe.sh GPU LOG_DIR ROUND_ROOT
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
[[ "${1:-}" =~ ^[0-9]+$ && $# == 3 ]] || { echo "Usage: bash $0 GPU LOG_DIR ROUND_ROOT"; exit 2; }
LOGD=$2
FMR=$3
mkdir -p "$LOGD"
trap 'echo $? > "$LOGD.rc"' EXIT
sha256sum --check scripts/probes/FM_PROBE.sha256
unset NVIDIA_TF32_OVERRIDE CUBLAS_WORKSPACE_CONFIG PYTORCH_TUNABLEOP_ENABLED TORCH_BLAS_PREFER_CUBLASLT TORCH_ALLOW_TF32_CUBLAS_OVERRIDE CUBLASLT_WORKSPACE_SIZE TORCH_CUDNN_V8_API_DISABLED
export CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$1
if [[ $(basename "$FMR") == s1probe ]]; then
  FMR=$(python scripts/supp/s1_probe_root.py "$FMR")
fi
echo "FM probe on GPU $1 for $FMR, log at $LOGD/fm.log"
python scripts/probes/retention_fm_loss.py run --round "$FMR" >> "$LOGD/fm.log" 2>&1
