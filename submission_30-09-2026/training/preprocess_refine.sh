#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 06:00:00
#SBATCH --job-name=prep_refine
#SBATCH --output=../logs/prep_refine_%j.out
#SBATCH --error=../logs/prep_refine_%j.err

# Usage: cd ~/Huawei/cascade && sbatch preprocess_refine.sh
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

python3 preprocess_refine.py "$@"
