#!/bin/bash
# Out-of-fold evaluation of the 5 shipped fold refiners + test-split eval of the
# full 8-model ensemble, with the SHIPPED inference settings (margin 10 mm,
# 8 TTA passes with +-5 deg rotation, stage 1 recomputed from the mesh).
# Produces predictions_all_stages.npz per fold for anchor_resample.py.
#
#   cd /vol/bitbucket/ag2124/cascade && bash doc_eval_cv.sh
set -u
W=../weights
OUT=../runs_cascade/eval_cv
mkdir -p ../logs $OUT
COMMON="--tta 8 --tta_rot_deg 5 --margin_mm 10 --stage1_tta 4 --stage1_from mesh --seed 0"

for k in 0 1 2 3 4; do
  sbatch -p a100 --gres=gpu:1 -c 6 -t 02:00:00 -J evcv$k -o ../logs/evcv${k}_%j.out \
    doc_run.sh evaluate_cascade.py --stage1_run $W/stage1 --refine_runs $W/refiner_0$k \
    --split cv --fold $k $COMMON --out_dir $OUT/fold$k
done

# 15-subject test split, all 8 refiners (what the shipped estimator does)
sbatch -p a100 --gres=gpu:1 -c 6 -t 02:00:00 -J evtest -o ../logs/evtest_%j.out \
  doc_run.sh evaluate_cascade.py --stage1_run $W/stage1 \
  --refine_runs $W/refiner_00 $W/refiner_01 $W/refiner_02 $W/refiner_03 $W/refiner_04 $W/refiner_05 $W/refiner_06 $W/refiner_07 \
  --split test $COMMON --out_dir $OUT/test8
