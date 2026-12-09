#!/bin/bash
# Quick GPU test of two-step play: CPU tests, sampling vs scoring checks, a short two-step warm
# start, PPO rounds of two-step C (with a resume) and B, a one-step C run with the same settings
# for timing, and the report test (the report must not reach the action directly).
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
R=${SMOKE_DIR:-$ROOT/runs/smoke_twostep}
PY=${PYTHON:-$ROOT/.venv/bin/python}
SFT1=$ROOT/runs/v1/sft_belief/adapter
export WANDB_PROJECT=belief-poker-smoke
rm -rf "$R"
mkdir -p "$R"
$PY tests/test_two_step.py
$PY smoke_checks.py twostep belief
$PY sft.py --mode twostep --out "$R/sft_twostep" --max-steps 20 --eval-K 1 --eval-names honest_caller,bluffer
common=(--stage 2 --eval-K 1 --final-K 1 --eval-names honest_caller,bluffer --eval-every-min 999)
$PY train_ppo.py --cond C --two-step --init-adapter "$R/sft_twostep/adapter" --out "$R/s2_C_2step" --hands 512 \
    --max-rounds 2 "${common[@]}"
$PY train_ppo.py --cond C --two-step --init-adapter "$R/sft_twostep/adapter" --out "$R/s2_C_2step" --hands 512 \
    --max-rounds 3 "${common[@]}"  # resumes
$PY train_ppo.py --cond B --two-step --init-adapter "$R/sft_twostep/adapter" --out "$R/s2_B_2step" --hands 256 \
    --max-rounds 1 "${common[@]}"
$PY train_ppo.py --cond C --init-adapter "$SFT1" --out "$R/s2_C_onestep" --hands 512 --max-rounds 2 "${common[@]}"
$PY report_test.py --runs-dir "$R" --out-dir "$R/report" --runs s2_C_2step --mode twostep --K 1
$PY - "$R" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1] + "/report/s2_C_2step.json"))
fixed = {n: r["shift"]["other"]["action_shift_fixed"] for n, r in d["results"].items()}
print("action_shift_fixed (must be 0):", fixed)
assert max(fixed.values()) < 1e-6
EOF
echo SMOKE_TWOSTEP_OK
