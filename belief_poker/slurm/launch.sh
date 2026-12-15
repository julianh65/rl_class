#!/bin/bash
# Main experiment: the warm starts, then PPO runs of A, B and C on all 16 training opponents.
#   slurm/launch.sh
# Optional: SEEDS="1 2 3", CONDS="A B C", TIME, BUDGET, SFT_TIME, SKIP_SFT=1 (reuse the warm starts
# already in runs/v1; they must be finished).
# 200 rounds of 512 hands, an eval every 60 min, final eval with K=12.
# Runs land in runs/v1/s2_<setup>_seed<n>.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
SEEDS=${SEEDS:-"1 2 3 4 5 6"}
CONDS=${CONDS:-"A B C"}
TIME=${TIME:-10:00:00}
BUDGET=${BUDGET:-8}   # training hours before the final eval (keep below TIME)
SFT_TIME=${SFT_TIME:-2:00:00}
OUT=$ROOT/runs/v1
SNAP=$ROOT/code_snapshots/v1
mkdir -p "$OUT" "$ROOT/code_snapshots" "$ROOT/logs"
if [ ! -d "$SNAP" ]; then cp -r "$ROOT/code" "$SNAP"; fi
cd "$ROOT"

dep_belief=; dep_action=
if [ -z "${SKIP_SFT:-}" ]; then
  jb=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J bp-sft-belief -t "$SFT_TIME" "$SNAP/slurm/job.sbatch" \
       sft.py --mode belief --out "$OUT/sft_belief" --base-eval)
  ja=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J bp-sft-action -t "$SFT_TIME" "$SNAP/slurm/job.sbatch" \
       sft.py --mode action --out "$OUT/sft_action")
  dep_belief="--dependency=afterok:$jb"; dep_action="--dependency=afterok:$ja"
  echo "sft_belief=$jb sft_action=$ja" | tee -a "$OUT/jobs.txt"
fi

for seed in $SEEDS; do
  for cond in $CONDS; do
    if [ "$cond" = A ]; then init=$OUT/sft_action/adapter; dep=$dep_action; else init=$OUT/sft_belief/adapter; dep=$dep_belief; fi
    name=s2_${cond}_seed${seed}
    j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$TIME" $dep "$SNAP/slurm/job.sbatch" \
        train_ppo.py --cond "$cond" --seed "$seed" --init-adapter "$init" --out "$OUT/$name" \
        --max-rounds 200 --budget-hours "$BUDGET" --epochs 1 --eval-every-min 60)
    echo "$name=$j"
  done
done | tee -a "$OUT/jobs.txt"
