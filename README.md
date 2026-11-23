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
- **Stage 3:** opponent switch. A stage-1 model continues training against Y = `bluffer`. The reward is either chips, or `belief_only`: only the belief digits are trained, on the belief score.

## Results so far

From the first run, `v1`; means of 3 seeds. The numbers come from `results/v1`.

- RL works. Against the training opponent, the model goes from 33–39% (warm start) to 93% of the best-response value, with A, B and C alike.
- Writing a belief doesn't help by itself: B ≈ A.
  - With only a chips reward, B's beliefs drift away from the exact posterior during training. Error, measured as total variation, goes from about 0.10 to 0.16.
  - The belief reward (C) keeps the error at about 0.11.
- Stage 2, pooled over the 12 unseen opponents: A 66%, B 67%, C 72%, warm start 53%. C is ahead in every seed, but there are only 3 seeds.
- Actions follow the stated belief only weakly.
  - Sensitivity measures how much the action changes when the belief is switched from "surely J" to "surely K". It is 0.17–0.32 for the models, against 0.56–0.66 for a perfect player.
  - RL doesn't change it.
- After the switch to Y, belief-only training lifts chips from 7% to 15% of the best-response value.

**Still running (as of Nov 23):**
- Stage-2 seed 4: A is done, B and C are running.
- Condition D: stage 1, then the belief-only switch, 3 seeds each.

## Layout

```
belief_poker/
  leduc.py         exact game, best response, posteriors, CFR+, card swap / counterfactual belief (D)
  opponents.py     scripted opponent profiles and the opponent sets
  prompts.py       prompt text and response templates
  policy.py        LM policy with constrained sampling (exact log-probs)
  sft.py           supervised warm start
  train_ppo.py     PPO: conditions A-D, stages 1-3 (docstring explains each)
  evaluate.py      exhaustive evaluation on all 288 situations (metric glossary in the docstring)
  report.py        one-row-per-run table for a launch directory
  smoke_checks.py  GPU preflight
  tests/           CPU tests: python3 tests/test_leduc.py; python3 tests/test_evaluate.py
  slurm/           job.sbatch (generic 1-GPU job), launch.sh (warm starts + stages 1-2),
                   launch_adapt.sh (stage 3), smoke*.sh
  setup/           setup_env.sh: venv + model download (Torch login node)
  analysis/        collect.py (Torch), summarize.py, s3_detail.py
results/v1/
  runs/<run>/eval_*.json   every evaluation (final + snapshots during training)
  results_v1.json          all evals plus training-log rows, made by analysis/collect.py
  summary.json             per-condition means across seeds (analysis/summarize.py)
  jobs.txt, rounds.json    Slurm job ids and round counts
```

Run names are `s<stage>_<condition>[_<reward>]_seed<n>`, for example `s2_C_seed1` and `s3_C_belief_only_seed2`.

The results snapshot was taken on Nov 23 at about 4:40 pm ET. LoRA adapters (127 MB each) and wandb files are not in the repo.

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

Without Torch, the CPU tests and the analysis scripts run locally:

```bash
python3 belief_poker/analysis/summarize.py results/v1
python3 belief_poker/analysis/s3_detail.py
```
