#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH --job-name=test_train
#SBATCH --output=logs/test_train_%j.out
#SBATCH --error=logs/test_train_%j.err

source ~/.bashrc
conda activate pinna
module load cuda/12.6.2

cd ~/Huawei

python3 train.py --epochs 2 --batch_size 2 --n_sample 4096 --val_every 1
