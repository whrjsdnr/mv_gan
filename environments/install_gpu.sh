#!/usr/bin/env bash
set -euo pipefail
# Teammate only. Supply an official PyTorch CUDA wheel index compatible with your driver.
# Does not alter the CPU .venv or uv.lock; no execution on the CPU development host.
if [[ $# -ne 1 || "$1" != https://download.pytorch.org/whl/cu* ]]; then
  echo 'Usage: bash environments/install_gpu.sh https://download.pytorch.org/whl/cu<verified-version>' >&2
  exit 2
fi
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python torch torchvision --index-url "$1"
uv pip install --python .venv-gpu/bin/python numpy opencv-python-headless scipy scikit-image pandas matplotlib pillow pyyaml psutil tqdm
uv pip install --python .venv-gpu/bin/python --no-deps -e .
.venv-gpu/bin/hcgan doctor
