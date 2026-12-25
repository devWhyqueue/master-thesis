#!/bin/bash
# CPU stage of exp-59. Usage from the exp-59 directory (create outputs/logs first):
#   sbatch -p <partition> --array=0-2  -o outputs/logs/%x-%A_%a.log jobs/cpu.sh --config configs/bracs.yaml screen
#   sbatch -p <partition> --array=0-29 -o outputs/logs/%x-%A_%a.log jobs/cpu.sh --config configs/bracs.yaml fit
#   sbatch -p <partition> -o outputs/logs/%x-%j.log jobs/cpu.sh --config configs/bracs.yaml lock
# Array index: split for screen, split * 10 + draw for fit. Analyze: repeat --config for both datasets, no array.
#SBATCH --job-name=exp59
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
index=${SLURM_ARRAY_TASK_ID:-}
if [[ -n "$index" ]]; then
    case "${*: -1}" in
        screen) set -- "$@" --split "$index" ;;
        fit) set -- "$@" --split "$((index / 10))" --draw "$((index % 10))" ;;
    esac
fi
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" python3 -u code "$@"
