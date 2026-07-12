#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -c 1
#SBATCH -t 04:00:00
#SBATCH --job-name=pinna_preprocess
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err

source ~/.bashrc
conda activate pinna

cd ~/Huawei

python3 preprocess.py --n_sample 32768 --pad 5
