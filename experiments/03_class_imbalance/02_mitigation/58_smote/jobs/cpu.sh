#!/bin/bash
# CPU stage of exp-58. Usage from the exp-58 directory (create outputs/logs first):
#   sbatch -p <partition> --array=0-29 -o outputs/logs/%x-%A_%a.log jobs/cpu.sh --config configs/bracs.yaml fit
# Array index: split * 10 + draw.
#SBATCH --job-name=exp58
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
index=$SLURM_ARRAY_TASK_ID
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" python3 -u code "$@" \
    --split "$((index / 10))" --draw "$((index % 10))"
