#!/bin/bash
# Residue 20 relative to shared fixed ligand reference points, and its PCA, for the CHARMM ligand forms
# (scripts/res20_fixedref_ligands.py). Covers the no-TMP runs, which the notebook's section 6c-fixed skips.
#   sbatch slurm/res20_fixedref_ligands.sbatch [--forms no_tmp ...]

#SBATCH --job-name=res20_fixedref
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
/n/home00/ewang03/.conda/envs/openMM/bin/python \
    /n/home00/ewang03/lab/shakhnovich_lab_GroEL/scripts/res20_fixedref_ligands.py "$@"
