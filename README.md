# Belief poker

NYU graduate RL class project by Julian Hunt and Nathan Monette.

An LLM plays Leduc poker. Before each action it writes down what it believes the opponent holds. We ask two questions:

1. Does rewarding accurate beliefs make it play better?
2. Do its actions actually depend on the belief it writes?

## Setup

- **Model and training:** Qwen3-4B-Instruct-2507 with LoRA, trained with PPO.
- **Game:** Leduc at the rank level, with cards J, Q and K (two copies each). It has an exact game tree with 288 decision situations, so best responses, posteriors and evaluations are all exact.
- **Response format:** every response follows a fixed template:
  ```
  Belief: J=<d> Q=<d> K=<d>
  Action: <word>
  ```
  Only the three digits and the action word are sampled, so log-probabilities are exact.
- **Opponents:** scripted profiles. The prompt includes a short scouting report on the opponent.

| Condition | Output | Reward |
|---|---|---|
| A | action only | chips |
| B | belief + action | chips |
| C | belief + action | chips, plus a log-score reward on the belief digits |
| D | belief + action | as C, plus belief-use training, described below |

**Condition D's belief-use training:** at about a quarter of decisions, at most one per hand, the belief line is overwritten with a belief near the exact posterior. The opponent's hidden card is then re-drawn from that belief, and the action is trained on the chips that follow.

**Training stages:**
- **Warm start:** supervised training on 32 scripted profiles. The targets are exact posteriors and soft best-response actions.
- **Stage 1:** PPO against one opponent, X = `honest_caller`.
- **Stage 2:** PPO against a family of 16 profiles, evaluated on profiles it never trained on.
- **Two-step (`--two-step`, B and C):** each decision is two model calls. The first sees the scouting report and writes the belief; the second sees the game state and that belief, but not the report, and picks the action. It starts from its own warm start (`sft.py --mode twostep`).
- **Training sets (`--train-set`, stage 2):** `subN` trains on N of the 16 training opponents (nested as N grows), `narrowN` on one of them plus near copies, and `wideN` on the N that are furthest apart. See `opponents.py`.
- **Stage 3:** opponent switch. A stage-1 model continues training against Y = `bluffer`. The reward is either chips, or `belief_only`: only the belief digits are trained, on the belief score.

## Results

All numbers are in `results/paper/tables.md`, made from the saved evaluation files by `belief_poker/analysis/paper_results.py`. Scores are chips as a % of the best response, pooled over 12 test opponents that are never trained on (the six hand-written ones and six held-out random ones).

| | Score | Seeds |
|---|---|---|
| Warm start (belief format) | 52.5% | 1 |
| A: action only | 65.4% | 6 |
| B: belief, chips reward | 69.0% | 6 |
| C: belief + log-score reward | 71.1% | 6 |
| Best fixed strategy that ignores the report | 60.2% | – |
| Always raise / Nash (CFR+) | 39.6% / 22.3% | – |

- C beats A (p = 0.001) and B beats A (p = 0.03). C vs B is not significant (2.2 points, p = 0.16), but without the belief reward B's beliefs drift further from the exact posterior (belief error 0.144 vs 0.114).
- The action uses the belief: replacing it with equal odds costs C 11 points, and replacing it with the exact posterior adds 8. The scouting report also reaches the action directly, not only through the belief.
- Two-step (the action sees the belief but not the report) costs about 4 points (B 65.0%, C 67.3%), and the action then depends on the belief much more.
- Training-opponent count and variety (C): one opponent gives 57% on the test opponents (97% on its own), below the report-blind baseline. Four near-identical opponents give 57%, four random ones 65%, and four spread-out ones 71%, the same as all sixteen. The best single predictor of a run's test score is how close the test opponents are to its nearest training opponent (r = 0.80 over 21 runs).

## Layout

```
belief_poker/
  leduc.py         exact game, best response, posteriors, CFR+, card swap / counterfactual belief (D)
  opponents.py     scripted opponent profiles, the opponent sets and the --train-set variants
  families.json    the random opponent sets every run used (loaded by opponents.py)
  prompts.py       prompt text and response templates
  policy.py        LM policy with constrained sampling (exact log-probs); one-step and two-step modes
  bottleneck.py    best play when the action sees only (game state, message): two-step ceilings and warm start
  sft.py           supervised warm start (belief, action and two-step formats)
  train_ppo.py     PPO: conditions A-D, stages 1-3, --two-step, --train-set (docstring explains each)
  evaluate.py      exhaustive evaluation on all 288 situations (metric glossary in the docstring)
  report_test.py   scouting-report test: swap or remove the report and measure the change in beliefs and actions
  report.py        one-row-per-run table for a launch directory
  smoke_checks.py  GPU preflight
  requirements.txt pinned package versions
  tests/           CPU tests (python3 belief_poker/tests/test_*.py)
  slurm/           job.sbatch (generic 1-GPU job), launch*.sh (one per experiment), smoke*.sh
  setup/           setup_env.sh: venv + model download (Torch login node)
  analysis/        paper_results.py (tables + figures), bottleneck_ceiling.py, report_summary.py,
                   summarize.py, s3_detail.py, collect.py (Torch)
results/
  paper/           tables.md, numbers.json, fig_*.png (made by analysis/paper_results.py)
  v1/runs/         warm starts; stage 1 and stage 2 for A, B, C (and D in stage 1); stage 3
  v1_report/       scouting-report test, one JSON per run
  v2/runs/         two-step: warm start and stage-2 B and C
  v3/runs/         training-opponent count (subN) and variety (narrow4, wide4); A seeds 5-6
  v*/results_v*.json  every evaluation of a launch plus the training-log rows (every 10 rounds:
                   return, KL, clipping, entropy, belief score), made by analysis/collect.py
```

Each run directory holds `eval_final.json` (the final evaluation, K = 12 samples per situation), `eval_round*.json` (evaluations during training) and `done.json` (rounds, hands, wall time).

Run names are `s<stage>_<condition>[_2step][_<train set>][_<reward>]_seed<n>`, for example `s2_C_seed1`, `s2_C_2step_seed2`, `s2_C_wide4_seed3` and `s3_C_belief_only_seed2`.

The base model is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) on Hugging Face. LoRA adapters (127 MB each) and wandb files are not in the repo. Eight of the adapters are at [julianh65/belief-poker-lora](https://huggingface.co/julianh65/belief-poker-lora): the three warm starts, one run each of A, B and C (the seed closest to the setup's mean), C two-step and C on the wide four-opponent set. Load one with `LMPolicy(mode, init_adapter=path)`, or pass it to `train_ppo.py --init-adapter`:

```bash
hf download julianh65/belief-poker-lora --include "C/*" --local-dir adapters   # adapter in adapters/C
```

## Main metrics

These are all in `evaluate.py`, all exact on the game tree.

- **%BR:** the model's chips divided by the best-response value against that opponent.
- **Pooled held-out:** total chips divided by total best-response value over the unseen opponents. Averaging %BR per opponent instead would overweight `rock`, whose best-response value is only 0.58.
- **Belief error (`belief_tv`):** reach-weighted total variation between the mean stated belief and the exact posterior.
- **Sensitivity:** total variation between the actions under the forced beliefs "surely J" and "surely K".
- **Oracle chips:** chips when the belief line is replaced by the exact posterior.
- **Regret, belief part vs action part (`regret_belief` / `regret_action`):** splits the one-step loss into a part caused by the stated belief and a part caused by not acting well on that belief.

Reference points:
- The CFR+ (Nash) strategy gets 35% against X, 27% against Y, and 22% pooled on the stage-2 unseen opponents.
- Always raising gets 40% pooled.

## Running it (Torch)

The scripts assume `ROOT=/scratch/jdh566/belief-poker`, `HF_HOME=/scratch/jdh566/.huggingface`, Slurm account `torch_pr_45_tandon_advanced`, and wandb entity `jdh566-new-york-university`.

To run under your own account:
- Replace those values. `grep -rn "jdh566\|torch_pr_45" belief_poker` lists every place.
- The wandb entity can also be set with `WANDB_ENTITY`.

On Torch, the code lives in `$ROOT/code`, a copy of `belief_poker/`. `launch.sh` copies it to `$ROOT/code_snapshots/<launch>`, so editing the code doesn't affect queued jobs.

```bash
# one time, on a login node: venv + model download (smoke.sh waits for SETUP_DONE in this log)
mkdir -p $ROOT/setup $ROOT/logs
bash $ROOT/code/setup/setup_env.sh 2>&1 | tee $ROOT/setup/setup_env.log

# end-to-end smoke test (prints SMOKE_ALL_OK)
cd $ROOT/code && sbatch -t 1:00:00 slurm/job.sbatch slurm/smoke.sh

# v1: warm starts, then stages 1 and 2 for A/B/C x seeds 1-3
cd $ROOT/code && LAUNCH=v1 S1_ROUNDS=160 S2_ROUNDS=200 S1_TIME=8:00:00 S2_TIME=10:00:00 \
  S1_BUDGET=6 S2_BUDGET=8 EXTRA_ARGS="--epochs 1 --eval-every-min 60" bash slurm/launch.sh

# stage 3 (switch to Y) from each stage-1 run
cd $ROOT/code && LAUNCH=v1 ROUNDS=40 bash slurm/launch_adapt.sh

# summary table
cd $ROOT/code && $ROOT/.venv/bin/python report.py $ROOT/runs/v1 --snippets 2
```

Condition D was submitted by hand, from a code snapshot that includes the D changes:

```bash
# stage 1
sbatch --export=ALL,CODE=$ROOT/code_snapshots/v1_beliefuse -J bp-s1_D_seed1 -t 8:00:00 \
  $ROOT/code_snapshots/v1_beliefuse/slurm/job.sbatch train_ppo.py --cond D --stage 1 --seed 1 \
  --init-adapter $ROOT/runs/v1/sft_belief/adapter --out $ROOT/runs/v1/s1_D_seed1 --max-rounds 160 \
  --budget-hours 6 --epochs 1 --eval-every-min 60

# then the belief-only switch
sbatch --export=ALL,CODE=$ROOT/code_snapshots/v1_beliefuse -J bp-s3_D_belief_only_seed1 -t 3:00:00 \
  $ROOT/code_snapshots/v1_beliefuse/slurm/job.sbatch train_ppo.py --cond D --stage 3 --reward belief_only \
  --seed 1 --init-adapter $ROOT/runs/v1/s1_D_seed1/adapter_final --out $ROOT/runs/v1/s3_D_belief_only_seed1 \
  --max-rounds 40 --budget-hours 2 --epochs 1 --eval-every-min 12 --final-K 12
```

Two-step runs (`results/v2`) and the training-opponent runs (`results/v3`):

```bash
# two-step warm start, then stage 2 for B and C
sbatch --export=ALL,CODE=$ROOT/code_snapshots/v2 -J bp-sft-twostep -t 2:00:00 \
  $ROOT/code_snapshots/v2/slurm/job.sbatch sft.py --mode twostep --out $ROOT/runs/v2/sft_twostep
SEEDS="1 2 3" bash $ROOT/code_snapshots/v2/slurm/launch_twostep.sh

# opponent count (A and C on sub1-sub8), variety (C on narrow4 and wide4), A seeds 5-6
SEEDS="1 2" bash $ROOT/code_snapshots/v3/slurm/launch_opps.sh
SEEDS="3" COUNTS="4" COUNT_CONDS="C" A_SEEDS="" bash $ROOT/code_snapshots/v3/slurm/launch_opps.sh
```

## Without a GPU

The CPU tests, the exact baselines and every table and figure run locally from the saved evaluations (Python 3.9+; matplotlib only for the figures):

```bash
for t in belief_poker/tests/test_*.py; do python3 $t || break; done
python3 belief_poker/analysis/paper_results.py           # results/paper/tables.md, numbers.json, fig_*.png
python3 belief_poker/analysis/bottleneck_ceiling.py      # report-blind and two-step ceilings
python3 belief_poker/analysis/report_summary.py results/v1_report
```
