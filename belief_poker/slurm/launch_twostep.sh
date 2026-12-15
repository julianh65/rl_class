#!/bin/bash
# Two-step runs (B and C with --two-step), after their own warm start.
#   slurm/launch_twostep.sh
# Optional: SEEDS="1 2 3", CONDS="B C", TIME, BUDGET, SFT_TIME, SKIP_SFT=1 (reuse runs/v2/sft_twostep).
# Same training settings as launch.sh. Two-step rounds take about 1.6x as long, so the training
# budget and time limit are larger (the budget must not stop a run before 200 rounds).
# Runs land in runs/v2/s2_<setup>_2step_seed<n>.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
SEEDS=${SEEDS:-"1 2 3"}
CONDS=${CONDS:-"B C"}
TIME=${TIME:-14:00:00}
BUDGET=${BUDGET:-11}   # training hours before the final eval (keep below TIME)
SFT_TIME=${SFT_TIME:-2:00:00}
OUT=$ROOT/runs/v2
SNAP=$ROOT/code_snapshots/v2
mkdir -p "$OUT" "$ROOT/code_snapshots" "$ROOT/logs"
if [ ! -d "$SNAP" ]; then cp -r "$ROOT/code" "$SNAP"; fi
cd "$ROOT"

dep=
if [ -z "${SKIP_SFT:-}" ]; then
  js=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J bp-sft-twostep -t "$SFT_TIME" "$SNAP/slurm/job.sbatch" \
       sft.py --mode twostep --out "$OUT/sft_twostep")
  dep="--dependency=afterok:$js"
  echo "sft_twostep=$js" | tee -a "$OUT/jobs.txt"
fi

for seed in $SEEDS; do
  for cond in $CONDS; do
    name=s2_${cond}_2step_seed${seed}
    j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$TIME" $dep "$SNAP/slurm/job.sbatch" \
        train_ppo.py --cond "$cond" --two-step --seed "$seed" --init-adapter "$OUT/sft_twostep/adapter" \
        --out "$OUT/$name" --max-rounds 200 --budget-hours "$BUDGET" --epochs 1 --eval-every-min 60)
    echo "$name=$j"
  done
done | tee -a "$OUT/jobs.txt"
