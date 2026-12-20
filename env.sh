#!/usr/bin/env bash
# Source in Bash from the project root after activating the Python environment.
CHEF_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATA_ROOT="${DATA_ROOT:-$CHEF_ROOT/data}"
export PYTHONPATH="$CHEF_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$DATA_ROOT/cache/libero/config}"
export HF_HOME="${HF_HOME:-$DATA_ROOT/cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
  export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-$CUDA_VISIBLE_DEVICES}"
fi
