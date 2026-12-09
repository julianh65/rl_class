#!/bin/bash
# Two-step stage-2 runs (conditions B and C with --two-step) from the two-step warm start.
#   SEEDS="1 2 3" CONDS="B C" slurm/launch_twostep.sh
# Same training settings as the v1 stage-2 runs: 200 rounds of 512 hands against the 16 training
# opponents, one PPO epoch per round, an eval every 60 min, final eval with K=12. Two-step rounds
# take about 1.6x as long, so the training budget and time limit are larger than v1's 8 h / 10 h
# (the budget must not stop a run before 200 rounds). Runs land in runs/v2/s2_<cond>_2step_seed<n>.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
SEEDS=${SEEDS:-"1 2 3"}
CONDS=${CONDS:-"B C"}
S2_TIME=${S2_TIME:-14:00:00}
S2_BUDGET=${S2_BUDGET:-11}   # training hours before the final eval (keep below S2_TIME)
OUT=$ROOT/runs/v2
SNAP=$ROOT/code_snapshots/v2
INIT=$OUT/sft_twostep/adapter
test -f "$INIT/adapter_model.safetensors"
mkdir -p "$ROOT/logs"
[ -f "$OUT/rounds.json" ] || echo '{"1": 160, "2": 200}' > "$OUT/rounds.json"
cd "$ROOT"
for seed in $SEEDS; do
  for cond in $CONDS; do
    name=s2_${cond}_2step_seed${seed}
    j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$S2_TIME" "$SNAP/slurm/job.sbatch" \
        train_ppo.py --cond "$cond" --two-step --stage 2 --seed "$seed" --init-adapter "$INIT" \
        --out "$OUT/$name" --max-rounds 200 --rounds-file "$OUT/rounds.json" --budget-hours "$S2_BUDGET" --epochs 1 --eval-every-min 60)
    echo "$name=$j"
  done
done | tee -a "$OUT/jobs.txt"
