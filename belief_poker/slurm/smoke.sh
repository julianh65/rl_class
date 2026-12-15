#!/bin/bash
# Short end-to-end GPU test of every code path: sampling checks, warm starts, PPO for each setup,
# a resume, a small training set, two-step play, the evaluation CLI, the demo and the report test.
# About 30 minutes on one H100: sbatch [-A <account> -p <partition>] -t 1:30:00 slurm/job.sbatch slurm/smoke.sh
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
R=${SMOKE_DIR:-$ROOT/runs/smoke}
PY=${PYTHON:-$ROOT/.venv/bin/python}
export WANDB_MODE=${WANDB_MODE:-disabled}
rm -rf "$R"
mkdir -p "$R"
opps=honest_caller,bluffer
for t in tests/test_*.py; do $PY "$t" > /dev/null; done
$PY smoke_checks.py belief action twostep
for mode in belief action twostep; do
  $PY sft.py --mode $mode --out "$R/sft_$mode" --max-steps 20 --eval-K 1 --eval-names $opps
done
ppo() {  # ppo <out name> <warm start> <rounds> <train_ppo.py options>
  local name=$1 init=$2 rounds=$3; shift 3
  $PY train_ppo.py --init-adapter "$R/sft_$init/adapter" --out "$R/$name" --max-rounds "$rounds" --hands 256 \
    --eval-K 1 --final-K 1 --eval-names $opps --eval-every-min 999 "$@"
}
ppo A action 1 --cond A
ppo B belief 1 --cond B
ppo C belief 1 --cond C
ppo C belief 2 --cond C   # resumes from the saved state
ppo C_sub2 belief 1 --cond C --train-set sub2
ppo C_2step twostep 1 --cond C --two-step
$PY evaluate.py --adapter "$R/C/adapter_final" --mode belief --opps $opps --K 1
$PY demo.py --adapter "$R/C/adapter_final" --mode belief --hands 1
$PY report_test.py --runs-dir "$R" --out-dir "$R/report" --runs C_2step --mode twostep --K 1
$PY - "$R" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1] + "/report/C_2step.json"))
fixed = {n: r["shift"]["other"]["action_shift_fixed"] for n, r in d["results"].items()}
print("two-step action shift with the belief fixed (must be 0):", fixed)
assert max(fixed.values()) < 1e-6
assert json.load(open(sys.argv[1] + "/C/done.json"))["round"] == 2
PYEOF
echo SMOKE_ALL_OK
