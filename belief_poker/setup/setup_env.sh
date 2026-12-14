#!/bin/bash
# One-time environment + model download for belief-poker (login node).
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
PYTHON=${PYTHON:-/usr/bin/python3}
mkdir -p "$ROOT"
cd "$ROOT"
export PIP_CACHE_DIR=$ROOT/.cache/pip TMPDIR=$ROOT/.cache/tmp
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
"$PYTHON" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -q transformers==4.57.1 peft==0.17.1 accelerate==1.16.0 safetensors==0.8.0 huggingface_hub==0.36.2 numpy==1.26.4 wandb==0.31.2
.venv/bin/python -c "import torch, transformers, peft, wandb; print(\"ok\", torch.__version__, transformers.__version__, peft.__version__, wandb.__version__)"
export HF_HOME=${HF_HOME:-/scratch/jdh566/.huggingface}
.venv/bin/python - <<"PY"
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-4B-Instruct-2507", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "tokenizer*"])
print("model at", p)
PY
echo SETUP_DONE
