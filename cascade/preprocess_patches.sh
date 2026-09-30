#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --job-name=patches
#SBATCH --output=../logs/patches_%j.out
#SBATCH --error=../logs/patches_%j.err

# CPU job: cut unlabelled patches from all 200 head meshes for pretraining.
source ~/.bashrc
conda activate pinna
cd ~/Huawei/cascade
mkdir -p ../logs
python3 preprocess_patches.py "$@"
