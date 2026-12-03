#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 06:00:00
#SBATCH --job-name=prep_refine
#SBATCH --output=../logs/prep_refine_%j.out
#SBATCH --error=../logs/prep_refine_%j.err

# CPU-only version of preprocess_refine.sh (no GPU needed for preprocessing).
# Usage: cd ~/Huawei/cascade && sbatch preprocess_refine_cpu.sh
source ~/.bashrc
conda activate pinna
cd ~/Huawei/cascade
mkdir -p ../logs

python3 preprocess_refine.py "$@"
