#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ../../shared

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
mkdir -p "$HF_HOME"

echo "=== Environment ==="
python --version
nvidia-smi || echo "No GPU detected"
echo "HF_HOME=$HF_HOME"
echo "Done. Activate with: source .venv/bin/activate"
