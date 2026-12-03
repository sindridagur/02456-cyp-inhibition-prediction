#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_fix_joint_class
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 00:30
#BSUB -o outputs/cyp_fix_joint_class_%J.out
#BSUB -e outputs/cyp_fix_joint_class_%J.err
set -euo pipefail

RUN_FOLDER="${RUN_FOLDER:-runs/reg-and-classification/atom_jepa/2026-11-30_11-02-29-atom_jepa-reg-and-classification-seed42}"
# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Keep Hugging Face cache consistent with the pre-download command in README.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'


python -u -m experiments.03_atom_jepa.multihead.fix_best --run-folder "$RUN_FOLDER"