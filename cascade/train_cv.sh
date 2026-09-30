#!/bin/bash
# Submits the 5 cross-validation folds of one component as 5 parallel jobs.
# Usage (from ~/Huawei/cascade):
#   bash train_cv.sh stage1
#   bash train_cv.sh pointnet2        # stage-2 refiner, PointNet++ arm
#   bash train_cv.sh ptv3             # stage-2 refiner, PTv3 arm
# Extra arguments are passed to the training script.
WHAT=${1:-pointnet2}
shift
for k in 0 1 2 3 4; do
    if [ "$WHAT" = "stage1" ]; then
        sbatch --job-name=s1_cv${k} train_stage1.sh cv $k "$@"
    else
        sbatch --job-name=ref_${WHAT}_cv${k} train_refine.sh $WHAT cv $k "$@"
    fi
done
