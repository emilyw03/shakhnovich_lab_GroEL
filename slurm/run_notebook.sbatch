#!/bin/bash
# Execute an analysis notebook in place (nbconvert), so a full re-run happens on a compute node.
#   sbatch slurm/run_notebook.sbatch notebooks/md_analysis_charmm_tmp.ipynb
#
# The openMM env was moved after it was built, so its `jupyter` launcher scripts and its installed kernel spec
# still point at /n/home00/ewang03/shakhnovich_lab/conda/envs/openMM/bin/python, which no longer exists.
# A correct kernel spec is written to a temporary folder here (JUPYTER_PATH) and nbconvert is run as a module,
# so nothing in the env is changed.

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
PY=/n/home00/ewang03/.conda/envs/openMM/bin/python

KDIR=$(mktemp -d)/jupyter
mkdir -p "$KDIR/kernels/python3"
cat > "$KDIR/kernels/python3/kernel.json" <<JSON
{"argv": ["$PY", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
 "display_name": "openMM", "language": "python"}
JSON
export JUPYTER_PATH="$KDIR"
export MPLBACKEND=Agg

$PY -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=10800 --ExecutePreprocessor.kernel_name=python3 "$REPO/$NB"
