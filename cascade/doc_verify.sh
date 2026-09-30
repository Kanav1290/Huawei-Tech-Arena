#!/bin/bash
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --job-name=verify
#SBATCH --output=/vol/bitbucket/ag2124/logs/verify_%j.out
# End-to-end check: imports, a RefineNet(ptv3) forward pass, and loading the
# real shipped checkpoints. If this prints "ALL OK" the eval jobs will run.
mkdir -p /vol/bitbucket/ag2124/logs
source /vol/bitbucket/ag2124/cascade/doc_env.sh
python3 - <<'EOF'
import torch, spconv, open3d, timm, torch_scatter
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("spconv", spconv.__version__, "torch_scatter", torch_scatter.__version__)
import sys; print("POINTCEPT_DIR ->", __import__("common").POINTCEPT_DIR)
from model_refine import RefineNet
from stage1 import PinnaLandmarkNet, load_stage1
from evaluate_cascade import load_refiner
dev = torch.device("cuda")
m = RefineNet(backbone="ptv3", local_refine=False, grid_size=0.01, drop_path=0.3).to(dev).eval()
x = torch.randn(1, 4096, 7, device=dev); x[:, :, 3:6] = torch.nn.functional.normalize(x[:, :, 3:6], dim=-1)
with torch.no_grad(): out = m(x)
print("RefineNet(ptv3) forward OK", tuple(out["fine"].shape))
s1, n = load_stage1("/vol/bitbucket/ag2124/weights/stage1", dev)
print("stage1 checkpoint OK, n_sample", n, "backend", s1.backend)
r, cfg = load_refiner("/vol/bitbucket/ag2124/weights/refiner_00", "best", dev)
print("refiner_00 checkpoint OK, margin", cfg["margin_mm"], "n_points", cfg["n_points"])
print("ALL OK")
EOF
