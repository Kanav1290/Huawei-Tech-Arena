#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --job-name=patches_ext
#SBATCH --output=../logs/patches_ext_%j.out
#SBATCH --error=../logs/patches_ext_%j.err
source ~/.bashrc
conda activate pinna
cd ~/Huawei/cascade
python3 preprocess_external.py "$@"
