#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -t 1-00:00:00
#SBATCH --output=../logs/mv_%j.out
#SBATCH --error=../logs/mv_%j.err

# Multi-view 2D stage-2 model.
#   sbatch --job-name=mv_holdout train_mv.sh holdout
#   sbatch --job-name=mv_cv0     train_mv.sh cv 0
#   sbatch --job-name=mv_all1    train_mv.sh all 0 --seed 1
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs
export HF_HUB_OFFLINE=1 TIMM_OFFLINE=1     # weights must already be cached (run smoke_mv.py on the login node once)

MODE=${1:-holdout}
FOLD=${2:-0}
shift $(( $# < 2 ? $# : 2 ))
echo "=== mv mode=$MODE fold=$FOLD extra=$@ ==="
python3 train_mv.py --mode $MODE --fold $FOLD "$@"
