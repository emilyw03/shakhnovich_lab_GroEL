#!/bin/bash
# UCBShift-X chemical shifts (amide H, N) for the MD frames picked by scripts/ucbshift/prep_frames.py.
# One job array; each task takes every N-th frame of frames.csv (N = array size) and skips frames already done,
# so resubmitting the same command finishes whatever a failed or timed-out task left.
#   sbatch --array=0-19 slurm/ucbshift_x.sbatch <run folder with frames.csv>
# About 30 s per frame on one core, 3.2 GB peak memory (measured 2026-12-15).

#SBATCH --job-name=ucbshift_x
#SBATCH --account=shakhnovich_lab
#SBATCH --partition=sapphire,shared
#SBATCH --time=0-01:30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=/n/home00/ewang03/scratch/GroEL/logs/%x_%A_%a.out
#SBATCH --error=/n/home00/ewang03/scratch/GroEL/logs/%x_%A_%a.err

set -euo pipefail
RUN=${1:?usage: sbatch --array=0-19 slurm/ucbshift_x.sbatch <run folder with frames.csv>}
SET=${2:-ensemble}

PY=/n/home00/ewang03/.conda/envs/ucbshift/bin/python
REPO=/n/home00/ewang03/lab/shakhnovich_lab_GroEL
$PY $REPO/scripts/ucbshift/run_ucbshift_x.py --frames "$RUN/frames.csv" --out "$RUN/shifts" --set "$SET" --ph 7
