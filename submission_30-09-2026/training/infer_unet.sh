#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH --job-name=infer_unet
#SBATCH --output=../logs/infer_unet_%j.out
#SBATCH --error=../logs/infer_unet_%j.err

# U-Net X/Z predictions for every mesh, keyed CSV in the original frame.
# Usage: sbatch infer_unet.sh [unet_run_dir]   (default runs_cascade/unet_holdout)
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
export HUAWEI_PROJECT_DIR=~/Huawei
RUN=${1:-~/Huawei/runs_cascade/unet_holdout}
cd ~/Huawei/unet
python3 -m pipeline_2d.infer_dataset \
    --checkpoint $RUN/best_model.pt \
    --mesh-dir ~/Huawei/Data/mesh \
    --output $RUN/unet_xz_all.csv \
    --device cuda
