#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -t 1-00:00:00
#SBATCH --job-name=ssl
#SBATCH --output=../logs/ssl_%j.out
#SBATCH --error=../logs/ssl_%j.err

# Self-supervised pretraining of the refiner backbone on head-scan patches.
#   sbatch pretrain_ssl.sh [extra pretrain_ssl.py args]
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs
python3 pretrain_ssl.py "$@"
