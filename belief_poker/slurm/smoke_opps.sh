#!/bin/bash
# Quick GPU test of --train-set: CPU tests, a narrow4 C run (evaluated on one of its near copies)
# with a resume, and a sub1 A run. Give the job at least 1 h: train_ppo.py pauses and resubmits
# itself when it is close to the Slurm time limit.
set -euo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
R=${SMOKE_DIR:-$ROOT/runs/smoke_opps}
PY=${PYTHON:-$ROOT/.venv/bin/python}
SFT=$ROOT/runs/v1
export WANDB_PROJECT=belief-poker-smoke
rm -rf "$R"
mkdir -p "$R"
$PY tests/test_train_sets.py
$PY tests/test_leduc.py > /dev/null
common=(--stage 2 --eval-K 1 --final-K 1 --eval-every-min 999 --epochs 1)
$PY train_ppo.py --cond C --train-set narrow4 --seed 1 --init-adapter "$SFT/sft_belief/adapter" --out "$R/s2_C_narrow4" \
    --hands 256 --max-rounds 1 --eval-names honest_caller,train_13,near1_0 "${common[@]}"
$PY train_ppo.py --cond C --train-set narrow4 --seed 1 --init-adapter "$SFT/sft_belief/adapter" --out "$R/s2_C_narrow4" \
    --hands 256 --max-rounds 2 --eval-names honest_caller,train_13,near1_0 "${common[@]}"  # resumes
$PY train_ppo.py --cond A --train-set sub1 --seed 2 --init-adapter "$SFT/sft_action/adapter" --out "$R/s2_A_sub1" \
    --hands 256 --max-rounds 2 --eval-names honest_caller,train_06 "${common[@]}"
$PY - "$R" <<'PYEOF'
import json, sys
import opponents as O
d = json.load(open(sys.argv[1] + "/s2_C_narrow4/eval_final.json"))
want = O.train_set("narrow4", 1)
assert d["train_names"] == want, d["train_names"]
assert set(d["metrics"]) == {"honest_caller", "train_13", "near1_0"}, list(d["metrics"])
assert d["metrics"]["near1_0"]["belief_tv"] < 0.5
a = json.load(open(sys.argv[1] + "/s2_A_sub1/eval_final.json"))
assert a["train_names"] == O.train_set("sub1", 2) == ["train_06"], a["train_names"]
assert json.load(open(sys.argv[1] + "/s2_C_narrow4/done.json"))["round"] == 2
print("train sets:", d["train_names"], a["train_names"])
PYEOF
echo SMOKE_OPPS_OK
