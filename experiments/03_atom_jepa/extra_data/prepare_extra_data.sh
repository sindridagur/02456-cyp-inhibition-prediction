#!/bin/bash
#BSUB -q hpc
#BSUB -J cyp_prepare_extra
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 04:00
#BSUB -o outputs/cyp_prepare_extra_%J.out
#BSUB -e outputs/cyp_prepare_extra_%J.err
set -euo pipefail

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Generate additional training data from novartis outputs
python -u -m experiments.03_atom_jepa.extra_data.prepare_extra_data
