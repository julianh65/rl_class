#!/bin/bash
# Opponent-count and variety runs: stage 2 with --train-set, from the v1 warm starts.
#   SEEDS="1 2" slurm/launch_opps.sh
# Count:   A and C trained on sub1, sub2, sub4 and sub8 (the 16-opponent runs are in runs/v1).
# Variety: C trained on narrow4 and wide4 (sub4 is the middle point).
# Also plain A for the seeds in A_SEEDS, to match the six seeds of B and C in runs/v1.
# Same settings as the v1 stage-2 runs: 200 rounds of 512 hands, one PPO epoch per round, an eval
# every 60 min, final eval with K=12. Runs land in runs/v3/s2_<cond>_<set>_seed<n>.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
SEEDS=${SEEDS:-"1 2"}
COUNTS=${COUNTS:-"1 2 4 8"}
COUNT_CONDS=${COUNT_CONDS:-"A C"}
VARIETY=${VARIETY:-"narrow4 wide4"}
A_SEEDS=${A_SEEDS:-"5 6"}
S2_TIME=${S2_TIME:-10:00:00}
S2_BUDGET=${S2_BUDGET:-8}   # training hours before the final eval (keep below S2_TIME)
OUT=$ROOT/runs/v3
SNAP=$ROOT/code_snapshots/v3
SFT=$ROOT/runs/v1
test -f "$SFT/sft_action/adapter/adapter_model.safetensors"
test -f "$SFT/sft_belief/adapter/adapter_model.safetensors"
test -f "$SNAP/train_ppo.py"
mkdir -p "$OUT" "$ROOT/logs"
[ -f "$OUT/rounds.json" ] || echo '{"1": 160, "2": 200}' > "$OUT/rounds.json"
cd "$ROOT"

submit() {  # submit <cond> <seed> <train-set or "">
  local cond=$1 seed=$2 set=$3 init name
  if [ "$cond" = A ]; then init=$SFT/sft_action/adapter; else init=$SFT/sft_belief/adapter; fi
  name=s2_${cond}${set:+_$set}_seed${seed}
  if [ -e "$OUT/$name" ]; then echo "skip $name (exists)" >&2; return; fi
  j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$S2_TIME" "$SNAP/slurm/job.sbatch" \
      train_ppo.py --cond "$cond" --stage 2 --seed "$seed" ${set:+--train-set $set} --init-adapter "$init" \
      --out "$OUT/$name" --max-rounds 200 --rounds-file "$OUT/rounds.json" --budget-hours "$S2_BUDGET" \
      --epochs 1 --eval-every-min 60)
  echo "$name=$j"
}

{
  for seed in $SEEDS; do
    for n in $COUNTS; do for cond in $COUNT_CONDS; do submit "$cond" "$seed" "sub$n"; done; done
    for set in $VARIETY; do submit C "$seed" "$set"; done
  done
  for seed in $A_SEEDS; do submit A "$seed" ""; done
} | tee -a "$OUT/jobs.txt"
