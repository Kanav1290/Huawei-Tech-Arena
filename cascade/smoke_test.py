"""
smoke_test.py

Run this once before submitting real jobs. It checks, in order:
  1. imports (pointnet2_ops, open3d, Pointcept if --backbone ptv3)
  2. RefineNet forward + backward on random data
  3. one real refine .npz through the dataset and the model (if present)
  4. stage-1 checkpoint loads and predicts on one processed .npz (if given)

    python smoke_test.py --backbone pointnet2
    python smoke_test.py --backbone ptv3 --stage1_run ../runs/20260829_161114_19585088
"""

import os
import glob
import time
import argparse
import numpy as np
import torch

from common import REFINE_DIR, PROCESSED_DIR
from dataset_refine import RefineDataset, collate_fn
from model_refine import RefineNet, refine_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="pointnet2", choices=["pointnet2", "ptv3"])
    ap.add_argument("--n_points", type=int, default=20480)
    ap.add_argument("--stage1_run", default=None)
    ap.add_argument("--decoder", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  torch={torch.__version__}")

    print("\n[1] imports")
    import open3d; print("  open3d", open3d.__version__)
    try:
        import pointnet2_ops; print("  pointnet2_ops ok")
    except Exception as e:
        print("  pointnet2_ops MISSING:", e)

    print("\n[2] model forward/backward on random data")
    model = RefineNet(backbone=args.backbone, decoder=args.decoder, local_refine=not args.decoder).to(device)
    print(f"  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    B, N = 2, args.n_points
    pts = torch.randn(B, N, 7, device=device) * 0.3
    pts[:, :, 3:6] = torch.nn.functional.normalize(pts[:, :, 3:6], dim=-1)
    gt = torch.randn(B, 85, 3, device=device) * 0.3
    t0 = time.time()
    out = model(pts)
    loss, comp = refine_loss(out, pts[:, :, :3], gt, w_uniform=1.0, endpoint_weight=2.0)
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  fine={tuple(out['fine'].shape)} coarse={tuple(out['coarse'].shape)} loss={float(loss):.3f} "
          f"comp={ {k: round(v, 3) for k, v in comp.items()} }  {time.time()-t0:.2f}s")
    if device.type == "cuda":
        print(f"  peak GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    print("\n[3] real refine npz")
    files = sorted(glob.glob(os.path.join(REFINE_DIR, "P*_left.npz")))
    if not files:
        print(f"  none in {REFINE_DIR} (run preprocess_refine.py first)")
    else:
        sid = os.path.basename(files[0]).replace("_left.npz", "")
        ds = RefineDataset([sid], REFINE_DIR, n_points=args.n_points, augment=True)
        batch = collate_fn([ds[0], ds[1]])
        d = np.load(files[0])
        print(f"  {sid}: stored {len(d['points'])} vertices, box {d['lo']} .. {d['hi']}")
        print(f"  batch points={tuple(batch['points'].shape)} landmarks={tuple(batch['landmarks'].shape)}")
        model.eval()
        with torch.no_grad():
            out = model(batch["points"].to(device))
        print(f"  forward ok, fine range {float(out['fine'].min()):.2f}..{float(out['fine'].max()):.2f}")

    if args.stage1_run:
        print("\n[4] stage 1")
        from stage1 import load_stage1, predict_stage1
        m, n_sample = load_stage1(args.stage1_run, device)
        f = sorted(glob.glob(os.path.join(PROCESSED_DIR, "P*_left.npz")))[0]
        d = np.load(f)
        p = predict_stage1(m, d["points"], d["centroid"], float(d["scale"][0]), n_sample, device, tta=2)
        gt = d["landmarks"] * float(d["scale"][0]) + d["centroid"]
        print(f"  {os.path.basename(f)}: MED vs GT = {np.linalg.norm(p - gt, axis=1).mean():.3f} mm")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
