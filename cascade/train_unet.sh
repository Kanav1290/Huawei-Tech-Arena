#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 1-00:00:00
#SBATCH --output=../logs/unet_%j.out
#SBATCH --error=../logs/unet_%j.err

# Retrains the 2.5D U-Net (component C) on CSF3 with the same split files
# as the 3D stages. Needs the repo's pipeline_2d/ and Example_notebook_data/
# copied to ~/Huawei/unet/ and trimesh installed in the pinna env.
#
# Usage (from ~/Huawei/cascade, after `python make_split.py`):
#   sbatch --job-name=unet_holdout train_unet.sh holdout
#   sbatch --job-name=unet_cv0     train_unet.sh cv0
#   sbatch --job-name=unet_all     train_unet.sh all
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
mkdir -p ~/Huawei/logs

TAG=${1:-holdout}
SPLIT=~/Huawei/cascade/splits/${TAG}.json
export HUAWEI_PROJECT_DIR=~/Huawei
cd ~/Huawei/unet

echo "=== unet tag=$TAG split=$SPLIT ==="
python3 -m pipeline_2d.generate_dataset \
    --split $SPLIT --contract ~/Huawei/unet/Example_notebook_data/configs/projection_dataset_contract_v1.json \
    --output-root ~/Huawei/Data/processed_2d_${TAG}

python3 -m pipeline_2d.train \
    --data-root ~/Huawei/Data/processed_2d_${TAG} \
    --checkpoint-dir ~/Huawei/runs_cascade/unet_${TAG} \
    --epochs 120 "${@:2}"
