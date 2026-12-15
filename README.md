# Belief poker

NYU graduate RL class project by Julian Hunt and Nathan Monette.

An LLM plays Leduc poker. Before each action it writes down what it believes the opponent holds. We ask two questions:

1. Does rewarding accurate beliefs make it play better?
2. Do its actions actually depend on the belief it writes?

## Setup

- **Model and training:** Qwen3-4B-Instruct-2507 with LoRA, trained with PPO.
- **Game:** Leduc poker, with cards J, Q and K (two copies each; suits don't matter). It has an exact game tree with 288 decision situations, so best responses, posteriors and evaluations are all exact.
- **Response format:** every response follows a fixed template:
  ```
  Belief: J=<d> Q=<d> K=<d>
  Action: <word>
  ```
  Only the three digits and the action word are sampled, so log-probabilities are exact.
- **Opponents:** scripted profiles. The prompt includes a short scouting report on the opponent.

| Setup | Output | Reward |
|---|---|---|
| A | action only | chips |
| B | belief + action | chips |
| C | belief + action | chips, plus a log-score reward on the belief digits |

**Training:**
- **Warm start:** supervised training on 32 scripted opponents. The targets are exact card probabilities and soft best-response actions.
- **PPO:** 200 rounds of 512 hands against 16 other scripted opponents, starting from the warm start.
- **Number of opponents (`--train-set subN`):** the same, on N of the 16 training opponents (nested as N grows).
- **Two-step (`--two-step`, B and C):** each decision is two model calls. The first sees the scouting report and writes the belief; the second sees the game state and that belief, but not the report, and picks the action. It starts from its own warm start (`sft.py --mode twostep`).

The test opponents are 12 others, never used in training: six hand-written styles and six random ones.

## Results

All numbers are in `results/paper/tables.md`, made from the saved evaluation files by `belief_poker/analysis/paper_results.py`. Scores are chips as a % of the best response, pooled over the 12 test opponents.

| | Score | Seeds |
|---|---|---|
| Warm start (belief format) | 52.5% | 1 |
| A: action only | 65.4% | 6 |
| B: belief, chips reward | 69.0% | 6 |
| C: belief + log-score reward | 71.1% | 6 |
| Best fixed strategy that ignores the report | 60.2% | – |
| Always raise / Nash (CFR+) | 39.6% / 20.5% | – |

- C beats A (p = 0.001) and B beats A (p = 0.03), by Welch's t-test on seed means; paired by seed, the p-values are 0.013 and 0.058. C vs B is not significant (2.2 points, p = 0.16), but without the belief reward B's beliefs drift further from the exact posterior (belief error 0.144 vs 0.114).
- The action uses the belief: replacing it with equal odds costs C 11 points, and replacing it with the exact posterior (rounded to the digits the model can write) adds 8. The scouting report also reaches the action directly, not only through the belief.
- Two-step (the action sees the belief but not the report) costs about 4 points (B 65.0%, C 67.3%), and the action then depends on the belief much more.
- Number of training opponents (C): trained on one opponent it scores 57.0% on the test opponents (97% on its own), below the report-blind baseline. The test score rises to 63%, 65%, 69% and 71% with 2, 4, 8 and 16 opponents.

## Layout

```
belief_poker/
  leduc.py         exact game, best response, card probabilities, Nash solver (CFR+)
  opponents.py     scripted opponents, the opponent sets and --train-set
  families.json    the random opponents every run used (loaded by opponents.py)
  prompts.py       prompt text and response templates
  policy.py        the language model with constrained sampling; one-step and two-step modes
  bottleneck.py    fitted play when the action sees only (game state, message): report-blind baseline
                   and two-step warm start
  sft.py           supervised warm start (belief, action and two-step formats)
  train_ppo.py     PPO for setups A, B and C, --two-step and --train-set
  evaluate.py      evaluation on all 288 situations (metric glossary in the docstring)
  demo.py          print a few hands played by an adapter, with its beliefs
  report_test.py   scouting-report test: swap or remove the report, measure the change in beliefs and actions
  common.py        run directories and logging
  smoke_checks.py  GPU check that sampling and scoring agree (used by slurm/smoke.sh)
  requirements.txt pinned package versions
  tests/           CPU tests
  analysis/        paper_results.py (tables + figures), bottleneck_ceiling.py, report_summary.py,
                   collect.py (made the results_v*.json files on the cluster)
  slurm/           job.sbatch (generic 1-GPU job), launch*.sh (one per experiment), smoke.sh
  setup/           setup_env.sh: venv + model download (cluster login node)
results/
  paper/           tables.md, numbers.json, fig_*.png (made by analysis/paper_results.py)
  v1/runs/         warm starts; A seeds 1-4, B and C seeds 1-6
  v1_report/       scouting-report test, one JSON per run
  v2/runs/         two-step: warm start, B and C
  v3/runs/         number of training opponents (sub1 to sub8); A seeds 5-6
  v*/results_v*.json  every evaluation of those runs, including the ones during training, plus the
                   training log every 10 rounds (return, KL, clipping, entropy, belief score)
```

Each run directory holds `eval_final.json` (the final evaluation, K = 12 samples per situation), and `done.json` (rounds, hands, wall time). New runs also write `eval_round*.json` during training; for the saved runs those are in `results_v*.json`. The warm starts differ: their final evaluation uses K = 8 and they write `sft_done.json`. A run's evaluation set is the 12 test opponents plus up to four of its training opponents, so scores "on training opponents" cover all of them for runs with 1-4 and four of them for runs with 8 or 16.

Run names are `s2_<setup>[_2step][_sub<N>]_seed<n>`, for example `s2_C_seed1`, `s2_C_2step_seed2` and `s2_A_sub4_seed1`. (`s2` is only a prefix.)

The base model is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) on Hugging Face. LoRA adapters (127 MB each) and wandb logs are not in the repo. The adapters are at [julianh65/belief-poker-lora](https://huggingface.co/julianh65/belief-poker-lora): the three warm starts, and one run each of A, B, C and C two-step (the seed closest to the setup's mean). The repo there also has `C_wide4`, from an experiment that is not in the paper. Load one with `LMPolicy(mode, init_adapter=path)`, or pass it to `train_ppo.py --init-adapter`:

```bash
hf download julianh65/belief-poker-lora --include "C/*" --local-dir adapters   # adapter in adapters/C
```

## Main metrics

These are all in `evaluate.py`. Each is exact on the game tree given the model's action table; the table itself is an average over K sampled responses per situation, so two evaluations of one adapter differ slightly (about a point of pooled score at K = 12).

- **%BR:** the model's chips divided by the best-response value against that opponent.
- **Score:** total chips divided by total best-response value over the 12 test opponents. Averaging %BR per opponent instead would overweight `rock`, whose best-response value is only 0.58.
- **Belief error (`belief_tv`):** reach-weighted total variation between the mean stated belief and the exact posterior.
- **Sensitivity:** total variation between the actions under the forced beliefs "surely J" and "surely K".
- **Oracle chips:** chips when the belief line is replaced by the exact posterior, rounded to digits.
- **Regret, belief part vs action part (`regret_belief` / `regret_action`):** splits the one-step loss into a part caused by the stated belief and a part caused by not acting well on that belief.

Reference points:
- The CFR+ (Nash) strategy gets 34% against `honest_caller`, 23% against `bluffer`, and 20.5% pooled on the test opponents. After 1000 iterations it can be exploited for 0.0003 chips per hand.
- Always raising gets 39.6% pooled.

## How to run

All commands are run from the repository root. Which steps you need depends on your machine:

| Goal | Steps | Needs |
|---|---|---|
| Check the reported numbers | 3, 4 | Python 3.9+, nothing else; about two minutes |
| Watch the trained model play a few hands | 1, 2, 5 | Python 3.11+; a GPU is faster but a CPU works |
| Re-evaluate a trained model | 1, 2, 6 | CUDA GPU with 12 GB or more |
| Train a model | 1, 2, 7 | CUDA GPU with 40 GB or more |
| Rerun every experiment | cluster section | Slurm cluster |

### 1. Install

CPU tests and result tables need only Python 3.9+ (standard library); regenerating the PNG figures needs `matplotlib`. GPU training and evaluation use the pinned packages in `belief_poker/requirements.txt`, which need Python 3.11 or newer (`accelerate==1.16.0` does not install on older versions):

```bash
python3 -m venv .venv      # python3 must be 3.11 or newer here, e.g. python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r belief_poker/requirements.txt
```

Adjust the PyTorch wheel index URL if your machine uses a different CUDA version.

### 2. Download the base model

Training and evaluation use [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). `transformers` downloads it automatically on first run, or you can prefetch it into `HF_HOME`:

```bash
python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-4B-Instruct-2507"))'
```

Set `BP_MODEL` to load from a local directory instead of the Hugging Face model ID.

### 3. Run the CPU tests

```bash
for t in belief_poker/tests/test_*.py; do python3 "$t" || exit 1; done
```

### 4. Rebuild tables and figures from the saved results

```bash
python3 belief_poker/analysis/paper_results.py        # writes results/paper/tables.md, numbers.json, fig_*.png
python3 belief_poker/analysis/bottleneck_ceiling.py   # report-blind baseline fit on other opponent sets (62.5% on the test set itself)
python3 belief_poker/analysis/report_summary.py results/v1_report   # scouting-report test in more detail
```

`paper_results.py` is the source of every reported number. The tables come out the same on every Python version; the last digits in `numbers.json` can differ, because Python 3.12 changed how `sum` rounds. In `bottleneck_ceiling.py` the `none` row is exact; the other rows are scores a fitted two-step strategy reaches, not proven maxima (see `bottleneck.py`).

### 5. Watch a trained model play

The trained adapters are public at [julianh65/belief-poker-lora](https://huggingface.co/julianh65/belief-poker-lora) (no login needed). Download one and play a few hands:

```bash
hf download julianh65/belief-poker-lora --include "C/*" --local-dir adapters
python3 belief_poker/demo.py --adapter adapters/C --mode belief --opps bluffer --hands 3
```

For every decision this prints the belief the model wrote, the exact card probabilities, and the probability of each action. It uses a CUDA GPU if there is one and the CPU otherwise.

### 6. Evaluate a trained model

```bash
python3 belief_poker/evaluate.py --adapter adapters/C --mode belief --K 12
```

This is the evaluation behind the reported scores: 12 sampled responses in each of the 288 situations, against the 12 test opponents and four training opponents. The result starts with the test score, `pooled %BR (12 opps): ...`, then the score with the belief replaced, then one line per opponent. Progress goes to stderr after each opponent.

- **Time:** on one H100, about 25 minutes for a `belief` adapter and 15 for an `action` one.
- **Expected value:** within about a point of the saved score, since responses are sampled (our check gave 71.2% for `C` and 64.9% for `A`). `--seed` fixes the sampling.
- **Desktop GPU:** add `--batch 16` on a 12 GB card or `--batch 32` on a 16 GB card. We measured these by capping the memory on an H200, not on a desktop card; the card needs bfloat16 support (RTX 30-series or newer). Without `--batch` it uses up to about 58 GB if that much is free. Smaller batches are slower, so start with the quick check below.
- **Quick check:** `--opps honest_caller,bluffer --K 2` takes a few minutes. `--no-swap` skips the runs with a replaced belief.

| Folder | `--mode` | Saved test score |
|---|---|---|
| `warm_start_action` | `action` | 50.0% |
| `warm_start_belief` | `belief` | 52.5% |
| `warm_start_twostep` | `twostep` | 52.2% |
| `A` | `action` | 64.9% |
| `B` | `belief` | 68.0% |
| `C` | `belief` | 71.3% |
| `C_twostep` | `twostep` | 68.6% |

### 7. Train a model

The saved runs used one H100 or H200 in bfloat16. Training peaked at 37 GB of GPU memory, and a 200-round run took about 4.6 hours. Pass `WANDB_MODE=disabled` to skip Weights & Biases logging, or omit it and set `WANDB_PROJECT` and optionally `WANDB_ENTITY`.

First train the warm start (`--mode action` for setup A, `--mode belief` for B and C, `--mode twostep` for `--two-step`), then run PPO:

```bash
WANDB_MODE=disabled python3 belief_poker/sft.py --mode belief --out runs/sft_belief
WANDB_MODE=disabled python3 belief_poker/train_ppo.py --cond C --seed 1 \
  --init-adapter runs/sft_belief/adapter --out runs/s2_C_seed1 \
  --max-rounds 200 --budget-hours 8 --epochs 1 --eval-every-min 60
```

For the other experiments use `--cond A`, `--cond B`, `--two-step` (B or C, from a `twostep` warm start) or `--train-set sub1` / `sub2` / `sub4` / `sub8`. Restarting the same command resumes from `state.pt`. On completion the run writes `adapter_final/`, `eval_final.json` and `done.json`.

Training stops at `--max-rounds` or after `--budget-hours`, whichever comes first, so on a slower GPU check `round` in `done.json` (every saved run completed 200). A new run will differ from the saved one with the same seed, so compare means over seeds.

Evaluate your run, and repeat the scouting-report test (own, omitted and swapped report against `honest_caller` and `bluffer`):

```bash
python3 belief_poker/evaluate.py --adapter runs/s2_C_seed1/adapter_final --mode belief --K 12
python3 belief_poker/report_test.py --runs-dir runs --out-dir runs/report --runs s2_C_seed1 --mode belief --K 12
python3 belief_poker/analysis/report_summary.py runs/report
```

## Rerunning every experiment on a Slurm cluster

The scripts in `belief_poker/slurm/` default to the paths, account and partitions we used on NYU's Torch cluster. On another account or cluster set the four variables below. The launch scripts leave out `-A` or `-p` if `SLURM_ACCOUNT` or `SLURM_PARTITION` is set to an empty string.

```bash
export BP_ROOT=/path/to/workdir HF_HOME=/path/to/hf_cache SLURM_ACCOUNT=<account> SLURM_PARTITION=<partition>

# once, on a login node, from the repository root: venv, base model, and a copy of the code
bash belief_poker/setup/setup_env.sh
cp -r belief_poker $BP_ROOT/code
cd $BP_ROOT/code

# end-to-end test on one GPU (about 30 minutes; prints SMOKE_ALL_OK)
sbatch -A $SLURM_ACCOUNT -p $SLURM_PARTITION -t 1:30:00 slurm/job.sbatch slurm/smoke.sh

# 1. warm starts, then A, B and C on 16 training opponents, seeds 1-6
bash slurm/launch.sh
# 2. two-step: warm start, then B and C, seeds 1-3
bash slurm/launch_twostep.sh
# 3. number of training opponents, once the warm starts from 1 have finished: A and C, seeds 1-2, then a third C seed at 4
bash slurm/launch_opps.sh
SEEDS=3 COUNTS=4 CONDS=C bash slurm/launch_opps.sh
```

Each launch script runs from its own frozen copy of the code in `$BP_ROOT/code_snapshots/`, so queued jobs don't see later edits. Delete that copy to pick up changes.

Together this is 41 PPO runs. To rebuild the tables from new runs, copy each run directory's `eval_final.json` and `done.json` (or `sft_done.json`) from `$BP_ROOT/runs/<launch>/<run>/` to `results/<launch>/runs/<run>/`. Clear the saved runs there first: `paper_results.py` uses every run it finds, and our A seeds 5-6 are in `v3`, not `v1`.
