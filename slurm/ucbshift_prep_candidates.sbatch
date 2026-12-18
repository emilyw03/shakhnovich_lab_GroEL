#!/bin/bash
# Build UCBShift-X inputs from the Monte Carlo loop candidates (scripts/ucbshift/prep_candidates.py):
# 1000 WT + 1000 M20I models, PDBFixer for missing heavy atoms, `reduce -build` for hydrogens.
#   sbatch slurm/ucbshift_prep_candidates.sbatch <run folder>
# About 1.5 s per model on one core, so ~50 min for all 2000. Writes pdbs/ and frames.csv into the run folder.

#SBATCH --job-name=ucbshift_prep_cand
#SBATCH --account=shakhnovich_lab
#SBATCH --partition=sapphire,shared
#SBATCH --time=0-02:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.out
#SBATCH --error=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.err

set -euo pipefail
OUT=${1:?usage: sbatch slurm/ucbshift_prep_candidates.sbatch <run folder>}
shift || true

PY=/n/home00/ewang03/.conda/envs/openMM/bin/python
REPO=/n/home00/ewang03/lab/shakhnovich_lab_GroEL
$PY $REPO/scripts/ucbshift/prep_candidates.py --out "$OUT" "$@"
