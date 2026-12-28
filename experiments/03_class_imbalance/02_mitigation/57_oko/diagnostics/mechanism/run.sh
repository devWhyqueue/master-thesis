#!/bin/bash
# Usage from the exp-57 directory:
#   sbatch -p gpu-2h --gpus=1 --array=0-29 -o outputs/logs/%x-%A_%a.log diagnostics/mechanism/run.sh run bracs
#   sbatch -p cpu-2h -o outputs/logs/%x-%j.log diagnostics/mechanism/run.sh summarize bracs
# Array index: split * 10 + draw.
#SBATCH --job-name=exp57-mechanism
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
flags=() task=()
if [[ -n "${SLURM_JOB_GPUS:-}" ]]; then flags+=(--nv); fi
if [[ "$1" != summarize ]]; then task+=(--task "$SLURM_ARRAY_TASK_ID"); fi
/usr/bin/apptainer exec "${flags[@]}" -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "diagnostics/mechanism/$1.py" --config "configs/$2.yaml" "${task[@]}"
