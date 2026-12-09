#!/bin/bash
# Submit one full launch: SFT warm starts, then stage-1 and stage-2 PPO runs.
#   LAUNCH=<name> S1_ROUNDS=<n> S2_ROUNDS=<n> slurm/launch.sh
# Optional: SEEDS="1 2 3", CONDS="A B C", S1_TIME, S2_TIME, SFT_TIME, STAGES="1 2",
# EXTRA_ARGS (passed to every train_ppo.py), SKIP_SFT=1 (reuse SFT adapters in the launch dir; with SFT_JOB_BELIEF / SFT_JOB_ACTION set,
# the PPO jobs wait for those SFT job ids to succeed).
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
LAUNCH=${LAUNCH:?set LAUNCH}
SEEDS=${SEEDS:-"1 2 3"}
CONDS=${CONDS:-"A B C"}
STAGES=${STAGES:-"1 2"}
S1_ROUNDS=${S1_ROUNDS:?}
S2_ROUNDS=${S2_ROUNDS:?}
S1_TIME=${S1_TIME:-10:00:00}
S2_TIME=${S2_TIME:-16:00:00}
SFT_TIME=${SFT_TIME:-2:00:00}
S1_BUDGET=${S1_BUDGET:-8.5}   # training hours before the final eval (keep below S1_TIME)
S2_BUDGET=${S2_BUDGET:-14}
OUT=$ROOT/runs/$LAUNCH
SNAP=$ROOT/code_snapshots/$LAUNCH
mkdir -p "$OUT" "$ROOT/code_snapshots" "$ROOT/logs"
# Round counts are read by each job when it starts, so they can be edited while jobs queue.
[ -f "$OUT/rounds.json" ] || echo "{\"1\": $S1_ROUNDS, \"2\": $S2_ROUNDS}" > "$OUT/rounds.json"
if [ ! -d "$SNAP" ]; then cp -r "$ROOT/code" "$SNAP"; fi
cd "$ROOT"

dep_belief=${SFT_JOB_BELIEF:+--dependency=afterok:$SFT_JOB_BELIEF}
dep_action=${SFT_JOB_ACTION:+--dependency=afterok:$SFT_JOB_ACTION}
if [ -z "${SKIP_SFT:-}" ]; then
  jb=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-sft-belief" -t "$SFT_TIME" "$SNAP/slurm/job.sbatch" \
       sft.py --mode belief --out "$OUT/sft_belief" --base-eval)
  ja=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-sft-action" -t "$SFT_TIME" "$SNAP/slurm/job.sbatch" \
       sft.py --mode action --out "$OUT/sft_action")
  dep_belief="--dependency=afterok:$jb"; dep_action="--dependency=afterok:$ja"
  echo "sft_belief=$jb sft_action=$ja" | tee -a "$OUT/jobs.txt"
fi

for stage in $STAGES; do
  if [ "$stage" = 1 ]; then rounds=$S1_ROUNDS; tl=$S1_TIME; bud=$S1_BUDGET; nice=0; else rounds=$S2_ROUNDS; tl=$S2_TIME; bud=$S2_BUDGET; nice=100; fi
  for seed in $SEEDS; do
    for cond in $CONDS; do
      if [ "$cond" = A ]; then init=$OUT/sft_action/adapter; dep=$dep_action; else init=$OUT/sft_belief/adapter; dep=$dep_belief; fi
      name=s${stage}_${cond}_seed${seed}
      j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t "$tl" --nice=$nice $dep "$SNAP/slurm/job.sbatch" \
          train_ppo.py --cond "$cond" --stage "$stage" --seed "$seed" --init-adapter "$init" \
          --out "$OUT/$name" --max-rounds "$rounds" --rounds-file "$OUT/rounds.json" --budget-hours "$bud" ${EXTRA_ARGS:-})
      echo "$name=$j"
    done
  done
done | tee -a "$OUT/jobs.txt"
