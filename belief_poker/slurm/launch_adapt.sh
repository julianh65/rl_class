#!/bin/bash
# Stage 3 (opponent switch): continue each stage-1 checkpoint against Y.
#   LAUNCH=v1 SMOKE_JOB=<id> ROUNDS=40 slurm/launch_adapt.sh
# Each job waits for its source stage-1 job (ids from runs/$LAUNCH/jobs.txt) and the smoke job.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
SLURM_ACCOUNT=${SLURM_ACCOUNT-torch_pr_45_tandon_advanced}
SLURM_PARTITION=${SLURM_PARTITION-h200_tandon,h100_tandon}
SBATCH_OPTS=(-o "$ROOT/logs/%x-%j.out")
[ -n "$SLURM_ACCOUNT" ] && SBATCH_OPTS+=(-A "$SLURM_ACCOUNT")
[ -n "$SLURM_PARTITION" ] && SBATCH_OPTS+=(-p "$SLURM_PARTITION")
LAUNCH=${LAUNCH:?}
ROUNDS=${ROUNDS:-40}
OUT=$ROOT/runs/$LAUNCH
SNAP=$ROOT/code_snapshots/${LAUNCH}_adapt
mkdir -p "$ROOT/logs"
[ -d "$SNAP" ] || cp -r "$ROOT/code" "$SNAP"
for seed in 1 2 3; do
  for spec in A:chips B:chips C:chips C:belief_only; do
    cond=${spec%%:*}; reward=${spec#*:}
    src=s1_${cond}_seed${seed}
    srcjob=$(grep -o "^$src=[0-9]*" "$OUT/jobs.txt" 2>/dev/null | tail -1 | cut -d= -f2 || true)
    deps=()
    if [ ! -e "$OUT/$src/done.json" ] && [ -n "$srcjob" ]; then deps+=("$srcjob"); fi
    [ -n "${SMOKE_JOB:-}" ] && deps+=("$SMOKE_JOB")
    dep=""
    if [ ${#deps[@]} -gt 0 ]; then dep="afterok:$(IFS=:; echo "${deps[*]}")"; fi
    name=s3_${cond}_${reward}_seed${seed}
    j=$(sbatch --parsable "${SBATCH_OPTS[@]}" --export=ALL,CODE="$SNAP" -J "bp-$name" -t 3:00:00 ${dep:+--dependency=$dep} \
        "$SNAP/slurm/job.sbatch" train_ppo.py --cond "$cond" --stage 3 --reward "$reward" --seed "$seed" \
        --init-adapter "$OUT/$src/adapter_final" --out "$OUT/$name" --max-rounds "$ROUNDS" \
        --budget-hours 2 --epochs 1 --eval-every-min 12 --final-K 12)
    echo "$name=$j dep=${dep:-none}"
  done
done | tee -a "$OUT/jobs.txt"
