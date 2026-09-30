# Cascade pinna landmark pipeline

Self-contained stage-2 refinement on top of the existing PointNet++ stage 1.
Copy this directory to `~/Huawei/cascade` on CSF3 and run everything from
there. Nothing here imports the old code in `~/Huawei/files`.

```text
mesh
 └─ stage 1: existing PointNet++ run (fixed crop, 8192 pts)    → coarse landmarks
     └─ tight box = bbox(coarse) + 6 mm, ALL vertices inside (~18k, 0.49 mm spacing)
         └─ stage 2: PointNet++ or PTv3 backbone
              heatmap + offset head            → coarse_k = Σ softmax(logit) · (x_i + offset_i)
              local RefineNet (k-NN, D-CPT)     → fine_k   = coarse_k + residual
              └─ TTA ×8, average over models, snap to mesh surface
                  └─ fuse X/Z with U-Net (existing pipeline_2d/ensemble_three.py)
```

## Requirements

- conda env `pinna` (torch, open3d, scipy, tqdm, `pointnet2_ops`)
- `~/Huawei/Pointcept` only if you train `--backbone ptv3`
- `~/Huawei/Data/{mesh,landmarks,processed}` and one PointNet++ stage-1 run,
  e.g. `~/Huawei/runs/20260829_161114_19585088`

## Run order

```bash
# 0. copy from laptop (PowerShell):  scp -r cascade m02979kg@csf3.itservices.manchester.ac.uk:Huawei/
cd ~/Huawei/cascade

# 1. sanity check: imports, forward/backward, stage-1 checkpoint (20 min job)
sbatch smoke_test.sh pointnet2 ../runs/20260829_161114_19585088
sbatch smoke_test.sh ptv3                     # only if you want the PTv3 arm

# 2. stage-2 training data (all vertices around every ear), ~1 h
sbatch preprocess_refine.sh

# 3. first experiment on the existing 170/15/15 split (test untouched)
#    all components are retrained from scratch: stage 1, stage 2 (two arms), U-Net
sbatch --job-name=s1_holdout train_stage1.sh holdout
sbatch --job-name=ref_pn2  train_refine.sh pointnet2 holdout
sbatch --job-name=ref_ptv3 train_refine.sh ptv3 holdout
python make_split.py                                            # split files for the U-Net
sbatch --job-name=unet_holdout train_unet.sh holdout            # needs ~/Huawei/unet, see below

# 4. evaluate on the 15 test subjects: stage 1 vs stage 2 vs +snap
sbatch eval_cascade.sh ../runs/20260829_161114_19585088 ../runs_cascade/<pn2 holdout run>
# both arms averaged:
sbatch eval_cascade.sh ../runs/20260829_161114_19585088 ../runs_cascade/<pn2 run> ../runs_cascade/<ptv3 run>

# 5. if step 4 beats 1.38 mm: 5-fold CV (5 parallel jobs each) for honest selection + ensemble
bash train_cv.sh stage1
bash train_cv.sh pointnet2
bash train_cv.sh ptv3
for k in 0 1 2 3 4; do sbatch --job-name=unet_cv$k train_unet.sh cv$k; done
# per-fold out-of-fold predictions (needed to retune the U-Net fusion):
EVAL_ARGS="--split cv --fold 0" sbatch eval_cascade.sh <stage1> ../runs_cascade/<cv0 run>   # ... folds 1-4
# test with the 5-model ensemble:
sbatch eval_cascade.sh <stage1> ../runs_cascade/<cv0> ../runs_cascade/<cv1> ../runs_cascade/<cv2> ../runs_cascade/<cv3> ../runs_cascade/<cv4>

# 6. final models on all 200 subjects, 3 seeds
sbatch --job-name=s1_all train_stage1.sh all 0 --seed 1
for s in 1 2 3; do sbatch --job-name=ref_all$s train_refine.sh pointnet2 all 0 --seed $s; done
sbatch --job-name=unet_all train_unet.sh all
```

## U-Net on CSF3

The U-Net code lives in the repo (`pipeline_2d/`, `Example_notebook_data/`).
Copy both to `~/Huawei/unet/` and make sure `trimesh` is in the env:

```powershell
scp -r C:\Users\gupta\directory\Huawei-Tech-Arena\pipeline_2d C:\Users\gupta\directory\Huawei-Tech-Arena\Example_notebook_data m02979kg@csf3.itservices.manchester.ac.uk:Huawei/unet/
```
```bash
conda activate pinna && pip install trimesh==4.12.2
```

`train_unet.sh <tag>` generates the depth images for that split into
`Data/processed_2d_<tag>` and trains into `runs_cascade/unet_<tag>`.

Logs go to `~/Huawei/logs/`, runs to `~/Huawei/runs_cascade/<timestamp>_<backbone>_<mode>_<jobid>/`
with `config.json`, `split.json`, `history.json`, `best_model.pt`, `last_model.pt`.
Validation runs every epoch; `best_model.pt` is updated whenever it improves.

## Useful evaluation switches (`EVAL_ARGS=...`)

| Flag | Effect |
|---|---|
| `--oracle_box` | place the stage-2 box on ground truth: upper bound if stage 1 were perfect |
| `--no_snap` | skip surface snapping |
| `--tta 1 --stage1_tta 1` | no test-time augmentation |
| `--iterate 2` | re-crop around the refined output and run stage 2 again |
| `--stage1_from mesh` | recompute stage-1 input from the PLY (deployment path) instead of `Data/processed` |
| `--which last` | use `last_model.pt` instead of `best_model.pt` |

`predictions.csv` in the eval directory has the columns the existing
`pipeline_2d/ensemble_three.py` expects (`subject_id, side, landmark_index,
contour, model_name, pred_x_mm, pred_y_mm, pred_z_mm, confidence`), in the
original mesh frame, so the U-Net fusion is applied exactly as before.

## Files

| File | Role |
|---|---|
| `common.py` | paths, constants, mesh/landmark loading, splits (same 15 test subjects as before), metrics, surface snapping |
| `stage1.py` | copy of the PointNet++ model so old checkpoints load, label-free stage-1 preprocessing, TTA inference |
| `preprocess_refine.py` | stores all vertices + normal + curvature around every ear (`Data/processed_refine`) |
| `dataset_refine.py` | jittered tight crops, fixed 40 mm normalisation, augmentation |
| `model_refine.py` | PointNet++ / PTv3 backbone, heatmap+offset head, k-NN local refiner, loss |
| `train_stage1.py` | retrains the stage-1 PointNet++ localiser from scratch (original recipe, same split modes) |
| `train_refine.py` | stage-2 training: holdout / 5-fold CV / all-subjects, fixed cosine schedule |
| `make_split.py` | writes `splits/*.json` for the U-Net so all components share one subject assignment |
| `train_unet.sh` | generates depth images and retrains the 2.5D U-Net on CSF3 |
| `evaluate_cascade.py` | full cascade with per-stage metrics, CSV export |
| `smoke_test.py` | one-minute check before queueing real jobs |
