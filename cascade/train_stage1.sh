#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 3-00:00:00
#SBATCH --output=../logs/stage1_%j.out
#SBATCH --error=../logs/stage1_%j.err

# Usage:
#   sbatch --job-name=s1_holdout train_stage1.sh holdout
#   sbatch --job-name=s1_cv0     train_stage1.sh cv 0
#   sbatch --job-name=s1_all1    train_stage1.sh all 0 --seed 1
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

MODE=${1:-holdout}
FOLD=${2:-0}
shift $(( $# < 2 ? $# : 2 ))

echo "=== stage1 mode=$MODE fold=$FOLD extra=$@ ==="
python3 train_stage1.py --mode $MODE --fold $FOLD "$@"
