#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH --job-name=check_pkg
#SBATCH --output=../logs/check_pkg_%j.out
#SBATCH --error=../logs/check_pkg_%j.err

# Usage: sbatch check_package.sh ~/Huawei/submission [torch]
#   second argument "torch" forces the pure-PyTorch PointNet++ port (no pointnet2_ops)
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
if [ "$2" = "torch" ]; then export PN2_FORCE_TORCH=1; echo "forcing pn2_torch backend"; fi
python3 check_package.py --package ${1:-~/Huawei/submission}
