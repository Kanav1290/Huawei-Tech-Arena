#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH --job-name=eval_cv
#SBATCH --output=../logs/eval_cv_%j.out
#SBATCH --error=../logs/eval_cv_%j.err

# Honest check of the anchor re-spacing on all 185 CV subjects: run each
# fold's refiner on its own validation subjects (which it never saw), save
# the predictions, then apply anchor_resample.py to the pooled 5 folds.
#
# Usage: sbatch eval_cv_anchor.sh <stage1_run> <fold0_run> <fold1_run> <fold2_run> <fold3_run> <fold4_run>
# Output: ../runs_cascade/eval_cv_<tag>/fold{0..4}/predictions_all_stages.npz + summary in the log.
source ~/.bashrc
conda activate pinna
module load cuda/12.6.2
cd ~/Huawei/cascade
mkdir -p ../logs

STAGE1=$1; shift
OUT=../runs_cascade/eval_cv_$SLURM_JOB_ID
k=0
for RUN in "$@"; do
    echo "=== fold $k: $RUN ==="
    python3 evaluate_cascade.py --stage1_run $STAGE1 --refine_runs $RUN \
        --split cv --fold $k --tta 8 --tta_rot_deg 5 $EVAL_EXTRA --out_dir $OUT/fold$k
    k=$((k+1))
done
echo
echo "=== anchor re-spacing on the pooled folds ==="
python3 anchor_resample.py $OUT/fold*/predictions_all_stages.npz
