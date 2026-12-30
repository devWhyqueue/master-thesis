#!/bin/bash
# Usage from the exp-60 directory (create outputs/logs first):
#   sbatch -p <gpu partition> --gpus=1 --array=0-29 -o outputs/logs/%x-%A_%a.log jobs/run.sh bracs fit
#   sbatch -p <cpu partition> -o outputs/logs/%x-%j.log jobs/run.sh bracs analyze
# Array index: split * 10 + draw. Finished units are skipped.
#SBATCH --job-name=exp60
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
flags=() task=()
if [[ -n "${SLURM_JOB_GPUS:-}" ]]; then flags+=(--nv); fi
if [[ "$2" == fit ]]; then task+=(--task "$SLURM_ARRAY_TASK_ID"); fi
/usr/bin/apptainer exec "${flags[@]}" -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u code --config "configs/$1.yaml" "$2" "${task[@]}"
