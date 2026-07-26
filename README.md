# 👂 Huawei Tech Arena: Pinna Landmark Detection

This repository contains our team's end-to-end pipeline for the Huawei 3D Ear Landmark Detection challenge. It uses a PointNet++ architecture with Adaptive Wing Loss heatmap supervision[cite: 1]. It also includes the exact bridging mechanics required to easily submit our model to the Huawei evaluation server.

## 📂 1. Repository Structure


**`data/`**
You must create this directory locally. Drop the raw Huawei `mesh/` and `landmarks/` folders inside. make preprocess will automatically create `visualisations/`, `processed/`, and `test_results/` in the root

**`src/`**
Contains all the Python source code. 
* **`dataset.py`**: PyTorch dataset, GPU FPS, augmentation, splits[cite: 1].
* **`model.py`**: PointNet++ encoder-decoder + heatmap heads[cite: 1].
* **`heatmap_loss.py`**: Gaussian target generation + Adaptive Wing Loss[cite: 1].
* **`train.py` & `evaluate.py`**: The training loops and test set evaluation[cite: 1].
* **`preprocess.py`**: Mesh loading, curvature, crop, FPS, normalise[cite: 1].
* **`stats.py`**: Data exploration (run before preprocessing)[cite: 1].
* **`config.py`**: Handles absolute and relative pathing for local/cluster execution.
* **`estimator.py`**: The submission bridge containing the `LandmarkExtractor` class required by the Huawei server.

**`Makefile`**
The control center for running local CPU tasks (environment setup, data stats, and preprocessing).

**`slurm/`**
Contains the `.sh` scripts (`train_full.sh`, `evaluate.sh`, `test_train.sh`) for submitting GPU jobs on the university cluster[cite: 1].

---

## 💻 2. Local Setup (CPU Safe)

You can set up the environment and process the data locally on your laptop (Windows/Mac/Linux).

1. Clone the repo and navigate into it.
2. Initialize the environment:
   `make venv`
3. Activate the environment:
   `source .venv/bin/activate` (On Windows: `.venv\Scripts\activate`)
4. Install base dependencies:
   `make setup`

*Note: `make setup` installs the standard Python packages. The custom PointNet++ CUDA kernels will fail to build on a standard laptop without an NVIDIA GPU—this is expected. You only need the CUDA kernels for the actual training phase on the cluster.*

---

## 📊 3. The Data Workflow

Once your raw data is placed in the `data/` folder, run these commands:

**Check Data & Bounds (Optional):**
`make stats`
This verifies the data loads correctly and saves test bounding-box images to `data/visualisations/`[cite: 1].

**Preprocess the Data:**
`make preprocess`
This runs once on the CPU and takes ~10 minutes[cite: 1]. It crops the meshes, computes 3D surface curvature, downsamples, and packs everything into 400 `.npz` files inside `data/processed/`[cite: 1]. 

---

## 🚀 4. Training (Requires GPU Cluster)

The PointNet++ model utilizes custom C++/CUDA operations, meaning **training cannot be done on a standard laptop.** 

**Step 1: Cluster Environment setup**
Use conda on the cluster to create the environment[cite: 1]:
`conda create -n pinna python=3.10 -y`
`conda activate pinna`
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu12`[cite: 1]
`pip install open3d numpy scipy matplotlib tqdm pandas ninja`[cite: 1]

**Step 2: Build pointnet2_ops (must be done on a GPU node)**
`git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git`[cite: 1]
`cd Pointnet2_PyTorch/pointnet2_ops_lib`[cite: 1]
`module load cuda/12.6.2`[cite: 1]
`pip install ninja`[cite: 1]
`pip install . --no-build-isolation`[cite: 1]

**Training PTv3**

PTv3 is pure PyTorch, so unlike PointNet++ it needs no compiled CUDA extension:

```bash
python3 src/train.py --backbone ptv3 --epochs 200 --batch_size 6 --n_sample 8192
python3 src/evaluate.py --tag ptv3 --split val
python3 src/evaluate.py --tag ptv3 --split test
```

`--device` defaults to `auto` (CUDA → Apple MPS → CPU), so this runs anywhere.

**Where to run it.** Prefer a CUDA box. `pointnet2_ops` provides the CUDA
farthest-point-sampling kernel, and without it the pure-PyTorch fallback
dominates the step time (~6s vs ~1.8s for the model itself at batch 6), which
turns a full 200-epoch run into roughly a day on a laptop. On Apple MPS a
reduced run is still perfectly usable for a smoke test:

```bash
python3 src/train.py --backbone ptv3 --epochs 2 --batch_size 2 --n_sample 2048 --val_every 1
```

**Step 3: Submit SLURM Jobs**
* **Smoke test (2 epochs, confirms pipeline works end to end):** `sbatch test_train.sh`[cite: 1]
* **Train:** `sbatch train_full.sh`[cite: 1]
* **Evaluate on held-out test set:** `sbatch evaluate.sh`[cite: 1]

---

## 🔀 5. Fusing Two Backbones (`fusion.py`)

PointNet++ and PTv3 win different contours, so combining them beats either
alone. Dump each model's predictions on **both** splits, then fuse:

```bash
make dump CKPT=checkpoints/pn2.pt  TAG=pointnet2
make dump CKPT=checkpoints/ptv3.pt TAG=ptv3
make fuse TAGS="pointnet2 ptv3"
```

Weights are fitted per (contour, axis) on the **validation** split, frozen, and
applied once to test. Do not fit on test — the reported number stops meaning
anything if you do. See [RESULTS.md](RESULTS.md) for the measured numbers.

Note `--smoothing` now defaults to `0.0`: B-spline smoothing made every run
measured so far worse (PTv3 went 1.429mm → 2.232mm).

---

## 🌉 6. How Submission Works (`estimator.py`)

The Huawei evaluation server does not use our training or dataset scripts. It passes a raw in-memory 3D mesh directly to our code. 

To handle this, we built `src/estimator.py`. When we submit, the Huawei server calls `LandmarkExtractor.extract()`. This script intercepts the raw mesh, runs our local preprocessing logic on the fly, passes the formatted data to our trained checkpoint, and denormalizes the output back to real-world coordinates.

It reuses the preprocessing functions from `preprocess.py` directly rather than
reimplementing them, so the inference path cannot drift from the training
contract. Verified on a real mesh: it recovers the same centroid and scale as
the stored training `.npz` for the same subject.

The backbone is read from the checkpoint, so the same file serves either model.
Two things worth knowing when choosing what to submit:

* **PTv3 needs no compiled extensions.** PointNet++ requires `pointnet2_ops`
  to build on the evaluation server; if that is a risk, PTv3 is the safer
  submission at near-identical accuracy.
* The inference path imports neither `open3d` nor `matplotlib` — only numpy,
  scipy, torch and trimesh.