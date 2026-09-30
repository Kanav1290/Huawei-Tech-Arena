#!/bin/bash
# Generic DoC Slurm wrapper for any cascade script. Resource flags go on the
# sbatch command line; everything after the script name is passed through.
#
#   cd /vol/bitbucket/ag2124/cascade
#   sbatch -p a100 --gres=gpu:1 -c 6 -t 3-00:00:00 -J ref_cv0 -o ../logs/ref_cv0_%j.out \
#       doc_run.sh train_refine.py --backbone ptv3 --mode cv --fold 0 --epochs 450 ...
#   sbatch -p a100 --gres=gpu:1 -c 6 -t 06:00:00 -J prep -o ../logs/prep_%j.out doc_run.sh preprocess_refine.py
#
# CPU-only scripts (preprocess_patches.py, anchor_resample.py, analyze_*.py) can
# run on the t4/training partitions without --gres, or on a lab box.
set -uo pipefail
source /vol/bitbucket/ag2124/cascade/doc_env.sh
echo "=== $(hostname)  job=${SLURM_JOB_ID:-none}  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU)"
echo "=== python3 $*"
python3 "$@"
echo "=== exit $?  $(date)"
