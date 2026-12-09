#!/bin/bash
# Generic single-GPU job: sbatch [opts] slurm/job.sbatch <script.py> [args...]
# CODE (env) selects the code snapshot to run; defaults to $BP_ROOT/code.
# Pass -A, -p and -o via sbatch (see slurm/launch*.sh).
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -uo pipefail
ROOT=${BP_ROOT:-/scratch/jdh566/belief-poker}
CODE=${CODE:-$ROOT/code}
cd "$CODE" || exit 2
export HF_HOME=${HF_HOME:-/scratch/jdh566/.huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export WANDB_PROJECT=${WANDB_PROJECT:-belief-poker}
export WANDB_CACHE_DIR=$ROOT/.cache/wandb WANDB_DATA_DIR=$ROOT/.cache/wandb TMPDIR=$ROOT/.cache/tmp
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$WANDB_CACHE_DIR" "$TMPDIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} code=$CODE start=$(date '+%F %T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ "$1" == *.sh ]]; then bash "$@"; else "${PYTHON:-$ROOT/.venv/bin/python}" "$@"; fi
rc=$?
echo "end=$(date '+%F %T') rc=$rc"
exit $rc
