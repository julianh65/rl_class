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

## How to run

All commands below are run from the repository root. Steps 3 and 4 need no GPU and no packages beyond Python 3.9+, and finish in seconds. Steps 5 to 7 need one CUDA GPU.

### 1. Install

CPU tests and result tables need only Python 3.9+ (standard library); regenerating the PNG figures needs `matplotlib`. GPU training and evaluation use the pinned packages in `belief_poker/requirements.txt`:

```bash
python3 -m venv .venv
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
python3 belief_poker/analysis/bottleneck_ceiling.py   # report-blind and two-step ceilings
python3 belief_poker/analysis/report_summary.py results/v1_report
python3 belief_poker/report.py results/v1/runs
```

### 5. Train one run on a single GPU (no Slurm)

Training runs directly on any single CUDA GPU without Slurm. Pass `WANDB_MODE=disabled` to skip Weights & Biases logging (or omit it and set `WANDB_PROJECT` and optionally `WANDB_ENTITY` to log runs).

First train the supervised warm-start adapter (`--mode action` for condition A, `--mode belief` for B/C/D, `--mode twostep` for `--two-step`):

```bash
WANDB_MODE=disabled python3 belief_poker/sft.py --mode belief --out runs/sft_belief
```

Then run PPO (example: condition C, stage 2, seed 1):

```bash
WANDB_MODE=disabled python3 belief_poker/train_ppo.py \
  --cond C --stage 2 --seed 1 \
  --init-adapter runs/sft_belief/adapter \
  --out runs/s2_C_seed1 \
  --max-rounds 200 --budget-hours 8 --epochs 1 --eval-every-min 60
```

Other experiment flags: `--cond A|B|C|D`, `--stage 1|2|3`, `--two-step` (with B or C and a `twostep` warm start), `--train-set sub1|sub2|sub4|sub8|narrow4|wide4` (stage 2), and `--reward belief_only` (stage 3). Restarting the same command resumes from `state.pt`. On completion the run writes `adapter_final/`, `eval_final.json`, and `done.json`.

### 6. Evaluate a published adapter

Eight trained adapters are public at [julianh65/belief-poker-lora](https://huggingface.co/julianh65/belief-poker-lora) (no login needed). Download one and evaluate it on the 12 test opponents:

```bash
hf download julianh65/belief-poker-lora --include "C/*" --local-dir adapters
python3 belief_poker/evaluate.py --adapter adapters/C --mode belief --stage 2 --K 12
```

The first line of output is the test score, `pooled %BR (12 opps): ...`. The evaluation samples 12 responses per situation, so expect the saved value to within about a point. Use `--batch 64` if the GPU runs out of memory.

| Folder | `--mode` | Saved test score |
|---|---|---|
| `warm_start_action` | `action` | 50.0% |
| `warm_start_belief` | `belief` | 52.5% |
| `warm_start_twostep` | `twostep` | 52.2% |
| `A` | `action` | 64.9% |
| `B` | `belief` | 68.0% |
| `C` | `belief` | 71.3% |
| `C_twostep` | `twostep` | 68.6% |
| `C_wide4` | `belief` | 70.6% |

### 7. Evaluate your own run

Exhaustive evaluation across all 288 situations (for `--mode belief`, `action`, or `twostep`):

```bash
python3 belief_poker/evaluate.py \
  --adapter runs/s2_C_seed1/adapter_final --mode belief --stage 2 --K 12 \
  --out runs/s2_C_seed1/eval_check.json
```

Scouting-report test (own, omitted, and swapped report against `honest_caller` and `bluffer`):

```bash
python3 belief_poker/report_test.py \
  --runs-dir runs --out-dir runs/report --runs s2_C_seed1 --mode belief --K 12
```

### Cluster (Slurm) batch scripts

The multi-seed launch scripts in `belief_poker/slurm/` (`launch.sh`, `launch_adapt.sh`, `launch_twostep.sh`, `launch_opps.sh`) and `belief_poker/setup/setup_env.sh` read `BP_ROOT`, `HF_HOME`, `SLURM_ACCOUNT`, and `SLURM_PARTITION` from the environment, defaulting to the NYU Torch cluster settings used for the saved runs. Pass `SLURM_ACCOUNT=""` or `SLURM_PARTITION=""` if your cluster does not use those flags.

The saved runs were launched with these commands. On the cluster the code lives in `$BP_ROOT/code`, a copy of `belief_poker/`, and each launch script copies it to `$BP_ROOT/code_snapshots/<launch>`, so queued jobs don't see later edits.

```bash
# one time, on a login node: venv and model download
bash belief_poker/setup/setup_env.sh
# end-to-end smoke test (prints SMOKE_ALL_OK)
cd $BP_ROOT/code && sbatch -A $SLURM_ACCOUNT -p $SLURM_PARTITION -t 1:00:00 slurm/job.sbatch slurm/smoke.sh

# v1: warm starts, then stages 1 and 2 for A, B, C, seeds 1-3 (later seeds added the same way with SEEDS and STAGES)
cd $BP_ROOT/code && LAUNCH=v1 S1_ROUNDS=160 S2_ROUNDS=200 S1_TIME=8:00:00 S2_TIME=10:00:00 \
  S1_BUDGET=6 S2_BUDGET=8 EXTRA_ARGS="--epochs 1 --eval-every-min 60" bash slurm/launch.sh
# v1 stage 3 (switch to the bluffer) from each stage-1 run
cd $BP_ROOT/code && LAUNCH=v1 ROUNDS=40 bash slurm/launch_adapt.sh

# v2: two-step warm start, then stage 2 for B and C
S=$BP_ROOT/code_snapshots/v2
sbatch -A $SLURM_ACCOUNT -p $SLURM_PARTITION -o "$BP_ROOT/logs/%x-%j.out" --export=ALL,CODE=$S \
  -J bp-sft-twostep -t 2:00:00 $S/slurm/job.sbatch sft.py --mode twostep --out $BP_ROOT/runs/v2/sft_twostep
SEEDS="1 2 3" bash $S/slurm/launch_twostep.sh

# v3: opponent count (A and C on sub1-sub8), variety (C on narrow4, wide4), A seeds 5-6, then a third C seed at 4
SEEDS="1 2" bash $BP_ROOT/code_snapshots/v3/slurm/launch_opps.sh
SEEDS="3" COUNTS="4" COUNT_CONDS="C" A_SEEDS="" bash $BP_ROOT/code_snapshots/v3/slurm/launch_opps.sh
```

Condition D (stage 1 only, plus a belief-only stage 3) was submitted by hand with `train_ppo.py --cond D` and the same settings as stage 1.
