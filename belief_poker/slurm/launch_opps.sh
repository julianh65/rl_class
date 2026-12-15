#!/bin/bash
# Number of training opponents: A and C on sub1, sub2, sub4 and sub8 (the 16-opponent runs are in
# runs/v1), from the v1 warm starts, which must be finished.
#   slurm/launch_opps.sh
# Optional: SEEDS="1 2", COUNTS="1 2 4 8", CONDS="A C", TIME, BUDGET.
# Same training settings as launch.sh. Runs land in runs/v3/s2_<setup>_sub<N>_seed<n>.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
SEEDS=${SEEDS:-"1 2"}
COUNTS=${COUNTS:-"1 2 4 8"}
CONDS=${CONDS:-"A C"}
TIME=${TIME:-10:00:00}
BUDGET=${BUDGET:-8}   # training hours before the final eval (keep below TIME)
OUT=$ROOT/runs/v3
SNAP=$ROOT/code_snapshots/v3
SFT=$ROOT/runs/v1
test -f "$SFT/sft_action/adapter/adapter_model.safetensors"
test -f "$SFT/sft_belief/adapter/adapter_model.safetensors"
mkdir -p "$OUT" "$ROOT/code_snapshots" "$ROOT/logs"
if [ ! -d "$SNAP" ]; then cp -r "$ROOT/code" "$SNAP"; fi
cd "$ROOT"

for seed in $SEEDS; do
  for n in $COUNTS; do
    for cond in $CONDS; do
      if [ "$cond" = A ]; then init=$SFT/sft_action/adapter; else init=$SFT/sft_belief/adapter; fi
      name=s2_${cond}_sub${n}_seed${seed}
      if [ -e "$OUT/$name" ]; then echo "skip $name (exists)" >&2; continue; fi
      j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$TIME" "$SNAP/slurm/job.sbatch" \
          train_ppo.py --cond "$cond" --train-set "sub$n" --seed "$seed" --init-adapter "$init" \
          --out "$OUT/$name" --max-rounds 200 --budget-hours "$BUDGET" --epochs 1 --eval-every-min 60)
      echo "$name=$j"
    done
  done
done | tee -a "$OUT/jobs.txt"
