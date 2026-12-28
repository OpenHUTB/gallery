#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -x "/home/yume/carla-env/bin/python" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    PYTHON_BIN="/home/yume/carla-env/bin/python"
fi

# 避免宿主机旧版 CUDA（如 CUDA 11.2）覆盖 PyTorch 自带的 CUDA/cuDNN 动态库
export LD_LIBRARY_PATH=""

cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" main.py "$@"
