#!/bin/bash
# Quick test of stage 3 (opponent switch) with both reward types.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
R=${SMOKE_DIR:-$ROOT/runs/smoke}
PY=${PYTHON:-$ROOT/.venv/bin/python}
export WANDB_PROJECT=belief-poker-smoke
rm -rf "$R/s3_C_belief_only" "$R/s3_A_chips"
$PY train_ppo.py --cond C --stage 3 --reward belief_only --init-adapter "$R/ppo_C/adapter_final" --out "$R/s3_C_belief_only" \
    --hands 256 --max-rounds 2 --eval-K 1 --final-K 1 --eval-names bluffer --eval-every-min 999 --epochs 1
$PY train_ppo.py --cond A --stage 3 --reward chips --init-adapter "$R/ppo_A/adapter_final" --out "$R/s3_A_chips" \
    --hands 256 --max-rounds 1 --eval-K 1 --final-K 1 --eval-names bluffer --eval-every-min 999 --epochs 1
echo SMOKE_ADAPT_OK
