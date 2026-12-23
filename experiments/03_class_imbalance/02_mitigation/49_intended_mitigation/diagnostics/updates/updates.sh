#!/bin/bash
# Usage from exp-49: sbatch -p <partition> --array=<i> -o <log> diagnostics/updates/updates.sh <output> <cuda|gcl> <dataset> [--steps N]
#SBATCH --job-name=e49-updates
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
here=$PWD/diagnostics
export APPTAINERENV_PYTHONPATH="$PWD/../52_efficient_lora/code:$here/gcl:$here/cuda"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=8
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
output=$1 method=$2 dataset=$3
shift 3
if [[ "$dataset" == bracs ]]; then
    mount=/home/space/datasets-sqfs/bracs-roi-tiles.sqfs:/tmp/bracs_roi_tiles:image-src=/
else
    mount=/home/space/datasets-sqfs/tcga-ut/patch.sqfs:/mnt/tcga-ut:image-src=/
fi
gpu=()
if [[ -n "${SLURM_JOB_GPUS:-}" ]]; then gpu=(--nv); fi
/usr/bin/apptainer exec "${gpu[@]}" -B /home/space:/home/space:ro -B /home/projects -B "$mount" \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "diagnostics/updates/${method}_updates.py" "$output" "$dataset" "$SLURM_ARRAY_TASK_ID" "$@"
