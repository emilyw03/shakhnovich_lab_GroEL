#!/bin/bash
# Execute an analysis notebook in place (nbconvert), so a full re-run happens on a compute node.
#   sbatch slurm/run_notebook.sbatch notebooks/md_analysis_charmm_tmp.ipynb

#SBATCH --job-name=run_notebook
#SBATCH --account=shakhnovich_lab
#SBATCH --partition=sapphire,shared
#SBATCH --time=0-04:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.out
#SBATCH --error=/n/home00/ewang03/scratch/GroEL/logs/%x_%j.err

set -euo pipefail
NB=${1:?usage: sbatch slurm/run_notebook.sbatch <notebook>}
REPO=/n/home00/ewang03/lab/shakhnovich_lab_GroEL
export MPLBACKEND=Agg
/n/home00/ewang03/.conda/envs/openMM/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=10800 "$REPO/$NB"
