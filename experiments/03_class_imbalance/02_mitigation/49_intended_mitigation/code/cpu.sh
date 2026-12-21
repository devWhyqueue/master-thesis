#!/bin/bash
# CPU stage of exp-49 (select-cuda, analyze, crosscheck). Usage from the exp-49 directory:
#   sbatch -p <partition> -o logs/cuda-v2/<name>-%j.log code/cpu.sh --config configs/bracs.yaml select-cuda
#SBATCH --job-name=exp49-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" python3 -u code "$@"
