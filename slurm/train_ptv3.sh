#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 2-00:00:00
#SBATCH --job-name=pinna_train_ptv3
#SBATCH --output=logs/train_ptv3_%j.out
#SBATCH --error=logs/train_ptv3_%j.err

source ~/.bashrc
conda activate pinna
module load cuda/12.6.2

cd ~/Huawei

# PTv3 needs no compiled extension itself, but pointnet2_ops is still worth
# having here: it supplies the CUDA farthest-point-sampling kernel, and the
# pure-PyTorch fallback is several times slower per step.
python3 src/train.py \
    --backbone ptv3 \
    --epochs 200 \
    --batch_size 6 \
    --lr 1e-3 \
    --n_sample 8192 \
    --smooth_weight 0.05 \
    --heatmap_weight 0.1 \
    --heatmap_sigma 0.05 \
    --val_every 5 \
    --early_stop_patience_checks 20

# dump predictions on both splits so fusion.py can combine PTv3 with PointNet++
python3 src/evaluate.py --tag ptv3 --split val
python3 src/evaluate.py --tag ptv3 --split test
