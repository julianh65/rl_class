#!/bin/bash
# Quick GPU test of condition D (belief-use training): a few stage-1 rounds, a resume,
# a belief-only switch round from the result, and one condition-C round (unchanged path).
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
R=${SMOKE_DIR:-$ROOT/runs/smoke}
PY=${PYTHON:-$ROOT/.venv/bin/python}
SFT=$ROOT/runs/v1/sft_belief/adapter
export WANDB_PROJECT=belief-poker-smoke
rm -rf "$R/s1_D" "$R/s3_D_belief_only" "$R/s1_C_check"
common=(--hands 256 --eval-K 1 --final-K 1 --eval-names honest_caller,bluffer --eval-every-min 999 --epochs 1)
$PY train_ppo.py --cond D --stage 1 --init-adapter "$SFT" --out "$R/s1_D" --max-rounds 3 "${common[@]}"
$PY train_ppo.py --cond D --stage 1 --init-adapter "$SFT" --out "$R/s1_D" --max-rounds 4 "${common[@]}"  # resumes
$PY train_ppo.py --cond D --stage 3 --reward belief_only --init-adapter "$R/s1_D/adapter_final" \
    --out "$R/s3_D_belief_only" --max-rounds 1 "${common[@]}"
$PY train_ppo.py --cond C --stage 1 --init-adapter "$SFT" --out "$R/s1_C_check" --max-rounds 1 "${common[@]}"
echo SMOKE_BELIEFUSE_OK
