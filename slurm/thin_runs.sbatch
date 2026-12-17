#!/bin/bash
# Thin finished production runs (scripts/thin_runs.py): dry topology + 1 frame per ns, requeued pieces stitched.
#   sbatch slurm/thin_runs.sbatch --tag no_tmp --copy-to <results dir> <job id> ...
# Reading the full-resolution trajectories is the slow part (~8 GB for a 1 us run split over three pieces).

#SBATCH --job-name=thin_runs
#SBATCH --account=shakhnovich_lab
#SBATCH --partition=sapphire,shared
#SBATCH --time=0-02:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.out
#SBATCH --error=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.err

set -euo pipefail
PY=/n/home00/ewang03/.conda/envs/openMM/bin/python
REPO=/n/home00/ewang03/lab/shakhnovich_lab_GroEL
$PY $REPO/scripts/thin_runs.py "$@"
