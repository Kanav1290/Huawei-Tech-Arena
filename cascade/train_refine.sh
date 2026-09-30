#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 3-00:00:00
#SBATCH --output=../logs/refine_%j.out
#SBATCH --error=../logs/refine_%j.err

# Usage:
#   sbatch --job-name=ref_pn2 train_refine.sh pointnet2 holdout
#   sbatch --job-name=ref_pn2_cv0 train_refine.sh pointnet2 cv 0
#   sbatch --job-name=ref_ptv3 train_refine.sh ptv3 holdout
#   sbatch --job-name=ref_all_s1 train_refine.sh pointnet2 all 0 --seed 1
# Anything after the third argument is passed straight to train_refine.py.
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

BACKBONE=${1:-pointnet2}
MODE=${2:-holdout}
FOLD=${3:-0}
shift $(( $# < 3 ? $# : 3 ))

echo "=== refine backbone=$BACKBONE mode=$MODE fold=$FOLD extra=$@ ==="
python3 train_refine.py --backbone $BACKBONE --mode $MODE --fold $FOLD "$@"
