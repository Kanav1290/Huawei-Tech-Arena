#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH --job-name=pinna_evaluate
#SBATCH --output=logs/evaluate_%j.out
#SBATCH --error=logs/evaluate_%j.err

source ~/.bashrc
conda activate pinna
module load cuda/12.6.2

cd ~/Huawei

python3 evaluate.py 
