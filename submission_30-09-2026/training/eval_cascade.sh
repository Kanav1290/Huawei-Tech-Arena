#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 03:00:00
#SBATCH --job-name=eval_cascade
#SBATCH --output=../logs/eval_cascade_%j.out
#SBATCH --error=../logs/eval_cascade_%j.err

# Usage:
#   sbatch eval_cascade.sh <stage1_run> <refine_run> [more refine runs...]
# e.g.
#   sbatch eval_cascade.sh ../runs/20260829_161114_19585088 ../runs_cascade/20260920_*_pointnet2_holdout_*
# Extra options can be set through the EVAL_ARGS env var, e.g.
#   EVAL_ARGS="--split cv --fold 0" sbatch eval_cascade.sh <stage1> <cv0 run>
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

STAGE1=$1
shift
python3 evaluate_cascade.py --stage1_run $STAGE1 --refine_runs "$@" $EVAL_ARGS
