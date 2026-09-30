#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --job-name=patches_ext
#SBATCH --output=../logs/patches_ext_%j.out
#SBATCH --error=../logs/patches_ext_%j.err

# CPU job: cut pretraining patches from an external head-mesh dataset.
#   sbatch preprocess_external.sh --src "../Data/external/hutubs/3D head meshes/*.ply" --name hutubs --scale 1000
source ~/.bashrc
conda activate pinna
cd ~/Huawei/cascade
mkdir -p ../logs
python3 preprocess_external.py "$@"
