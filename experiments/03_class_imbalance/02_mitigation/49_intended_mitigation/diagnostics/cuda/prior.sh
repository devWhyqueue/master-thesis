#!/bin/bash
# Prior-correction check on stored runs. Usage from the exp-49 directory:
#   sbatch -p cpu-5h -o logs/cuda-prior/%x-%j.log diagnostics/cuda/prior.sh <dataset> <output.json>
#SBATCH --job-name=cuda-prior
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u diagnostics/cuda/prior.py --config "configs/$1.yaml" --output "$2"
