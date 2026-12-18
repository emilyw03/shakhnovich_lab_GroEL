#!/bin/bash
# Fit MD / MC / MD+MC ensembles to the experimental M20I-vs-WT shifts and draw the figures.
#   sbatch slurm/ucbshift_fit_mc.sbatch            # fit, then plot
#   sbatch slurm/ucbshift_fit_mc.sbatch --plot-only

#SBATCH --job-name=ucbshift_fit_mc
#SBATCH --account=shakhnovich_lab
#SBATCH --partition=sapphire,shared
#SBATCH --time=0-01:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.out
#SBATCH --error=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.err

set -euo pipefail
export MPLBACKEND=Agg
PY=/n/home00/ewang03/.conda/envs/openMM/bin/python
REPO=/n/home00/ewang03/lab/shakhnovich_lab_GroEL

if [ "${1:-}" != "--plot-only" ]; then
    $PY $REPO/scripts/ucbshift/fit_mc_ensemble.py
fi
$PY $REPO/scripts/ucbshift/plot_mc_fit.py
