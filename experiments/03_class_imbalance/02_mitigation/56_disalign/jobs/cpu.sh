#!/bin/bash
# CPU stage of exp-56. Usage from the exp-56 directory (create outputs/logs first):
#   sbatch -p cpu-2h -o outputs/logs/%x-%j.log jobs/cpu.sh --config configs/bracs.yaml fit --split 0
# Two threads as in the diagnostics, whose validation scores the fits must reproduce.
#SBATCH --job-name=exp56
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=2
export APPTAINERENV_MKL_NUM_THREADS=2
export APPTAINERENV_OMP_NUM_THREADS=2
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" python3 -u code "$@"
