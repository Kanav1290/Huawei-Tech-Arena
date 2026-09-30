#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:20:00
#SBATCH --job-name=smoke
#SBATCH --output=../logs/smoke_%j.out
#SBATCH --error=../logs/smoke_%j.err

# Usage: sbatch smoke_test.sh pointnet2 [stage1_run_dir]
#        sbatch smoke_test.sh ptv3
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

BACKBONE=${1:-pointnet2}
STAGE1=${2:-../runs/20260829_161114_19585088}
python3 smoke_test.py --backbone $BACKBONE --stage1_run $STAGE1
