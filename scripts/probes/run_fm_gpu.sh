#!/usr/bin/env bash
# First-time v044 calibration on the 12 retained tasks in round3/config.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
sha256sum --check scripts/probes/FM_PROBE.sha256
if [[ "${1:-}" == check ]]; then exit 0; fi
[[ "${1:-}" =~ ^[0-9]+$ && "${2:-full}" == full ]] || { echo "Usage: bash $0 GPU full"; exit 2; }
unset NVIDIA_TF32_OVERRIDE CUBLAS_WORKSPACE_CONFIG PYTORCH_TUNABLEOP_ENABLED TORCH_BLAS_PREFER_CUBLASLT TORCH_ALLOW_TF32_CUBLAS_OVERRIDE CUBLASLT_WORKSPACE_SIZE TORCH_CUDNN_V8_API_DISABLED
export CUDA_VISIBLE_DEVICES="$1" MUJOCO_EGL_DEVICE_ID="$1" APRPT_FM_GPU_TESTS=1 APRPT_FM_TOL=0
report=$(python -m pytest -m gpu -q -s tests/test_fm_probe.py) || { echo "$report"; exit 1; }
echo "$report"
grep -Eq '(^| )2 passed(,| |$)' <<< "$report" || { echo "Both v044 GPU tests must pass"; exit 1; }
python scripts/probes/retention_fm_loss.py run --after-gpu-tests
