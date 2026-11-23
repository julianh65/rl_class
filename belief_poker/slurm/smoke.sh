#!/bin/bash
# Short end-to-end test of every code path (run inside a GPU job via job.sbatch-like env).
set -euo pipefail
# wait (up to 40 min) for the one-time environment + model setup
for i in $(seq 80); do grep -q SETUP_DONE /scratch/jdh566/belief-poker/setup/setup_env.log && break; sleep 30; done
grep -q SETUP_DONE /scratch/jdh566/belief-poker/setup/setup_env.log
R=${SMOKE_DIR:-/scratch/jdh566/belief-poker/runs/smoke}
rm -rf "$R"
mkdir -p "$R"
PY=/scratch/jdh566/belief-poker/.venv/bin/python
export WANDB_PROJECT=belief-poker-smoke
$PY smoke_checks.py
$PY sft.py --mode belief --out "$R/sft_belief" --max-steps 30 --eval-K 1 --eval-names honest_caller,bluffer --base-eval
$PY sft.py --mode action --out "$R/sft_action" --max-steps 30 --eval-K 1 --eval-names honest_caller,bluffer
$PY train_ppo.py --cond C --stage 1 --init-adapter "$R/sft_belief/adapter" --out "$R/ppo_C" --hands 512 \
    --max-rounds 2 --eval-K 1 --final-K 1 --eval-names honest_caller,bluffer --eval-every-min 0
# resume path: one more round from the saved state
$PY train_ppo.py --cond C --stage 1 --init-adapter "$R/sft_belief/adapter" --out "$R/ppo_C" --hands 512 \
    --max-rounds 3 --eval-K 1 --final-K 1 --eval-names honest_caller,bluffer --eval-every-min 999
$PY train_ppo.py --cond A --stage 2 --init-adapter "$R/sft_action/adapter" --out "$R/ppo_A" --hands 128 \
    --max-rounds 2 --eval-K 1 --final-K 1 --eval-names train_00,bluffer --eval-every-min 999
echo SMOKE_ALL_OK
