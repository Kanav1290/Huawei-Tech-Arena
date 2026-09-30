"""
smoke_mv.py

Checks for the multi-view model before queueing training:
  1. render one real ear from the 5 views; report visible landmarks per view
  2. round-trip: project GT -> lift back through the rendered depth; the
     error on visible landmarks must be well under 1 mm (validates the maths)
  3. build MVNet (downloads/caches pretrained weights on the login node),
     forward + loss on one batch
  4. timing of one dataset item (rendering cost)

    python smoke_mv.py [--encoder convnext_tiny] [--cpu]
"""

import glob
import os
import time
import argparse
import numpy as np
import torch

from common import REFINE_DIR
from dataset_mv import MultiViewDataset, collate_mv
from model_mv import MVNet, mv_loss
from mv_render import lift_to_3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="convnext_tiny")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    files = sorted(glob.glob(os.path.join(REFINE_DIR, "P*_left.npz")))
    sid = os.path.basename(files[0]).replace("_left.npz", "")
    ds = MultiViewDataset([sid], REFINE_DIR, augment=False)
    t0 = time.time(); item = ds[0]; dt = time.time() - t0
    print(f"[1] {sid} left: images {tuple(item['images'].shape)}  render time {dt:.2f}s")
    vis = item["visible"].numpy()
    print("    visible landmarks per view:", vis.sum(1).tolist(), "of 85")

    # [2] round trip
    lm = item["landmarks"].numpy(); errs = []
    for k in range(len(ds.views)):
        p3 = lift_to_3d(item["pixels"][k].numpy(), item["depths"][k].numpy(), item["R"][k].numpy())
        e = np.linalg.norm(p3 - lm, axis=1) * 40.0
        errs.append(e[vis[k]])
    errs = np.concatenate(errs)
    print(f"[2] project->lift round trip on visible landmarks: mean {errs.mean():.3f} mm, max {errs.max():.3f} mm  "
          f"({'OK' if errs.mean() < 0.5 else 'PROBLEM'})")
    # same round trip through the MODEL's differentiable lift (the path used in training)
    p3d, has = MVNet.lift(item["pixels"], item["depths"], item["R"])
    e = (torch.norm(p3d - item["landmarks"][None], dim=-1) * 40.0).numpy()
    m = vis & has.numpy()
    print(f"[2b] model.lift round trip: mean {e[m].mean():.3f} mm, max {e[m].max():.3f} mm  "
          f"({'OK' if e[m].mean() < 0.5 else 'PROBLEM'})")

    # [3] model
    t0 = time.time()
    model = MVNet(encoder=args.encoder, pretrained=True).to(device)
    print(f"[3] {args.encoder}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, built in {time.time()-t0:.1f}s")
    batch = collate_mv([ds[0], ds[1]])
    for k in ("pixels", "visible", "landmarks"):
        batch[k] = batch[k].to(device)
    out = model(batch["images"].to(device), batch["depths"].to(device), batch["R"].to(device))
    loss, comp = mv_loss(out, batch)
    loss.backward()
    print(f"    logits {tuple(out['logits'].shape)} fused {tuple(out['fused'].shape)} loss={float(loss):.3f} {comp}")
    if device.type == "cuda":
        print(f"    peak GPU mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("\nSMOKE MV PASSED")


if __name__ == "__main__":
    main()
