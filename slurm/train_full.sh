#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 2-00:00:00
#SBATCH --job-name=pinna_train
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

source ~/.bashrc
conda activate pinna
module load cuda/12.6.2

cd ~/Huawei

python3 train.py \
    --epochs 200 \
    --batch_size 6 \
    --lr 1e-3 \
    --n_sample 8192 \
    --smooth_weight 0.05 \
    --heatmap_weight 0.1 \
    --heatmap_sigma 0.05 \
    --val_every 5 \
    --early_stop_patience_checks 20
