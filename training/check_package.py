"""
check_package.py

Runs the packaged LandmarkExtractor exactly as the challenge would (trimesh
mesh in, two (85,3) arrays out) on the held-out test subjects and reports
the competition metric. Should reproduce the evaluate_cascade.py number for
the same models (1.207 mm for the 10-fold set).

    python check_package.py --package ~/Huawei/submission [--subjects P0001 ...]
"""

import os
import sys
import time
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()
    pkg = os.path.abspath(os.path.expanduser(args.package))

    # data paths from the cascade copy in ~/Huawei (the package itself has no data)
    from common import load_split, mesh_path, landmark_path, load_landmarks
    subjects = args.subjects or load_split(None)["test"]
    files = {sid: (mesh_path(sid), {s: landmark_path(sid, s) for s in ("left", "right")}) for sid in subjects}

    # from here on use ONLY the package's modules and its own Pointcept copy (not the cluster's):
    # forget the cascade modules, point HUAWEI_DIR at the package, drop the cascade dir from sys.path
    for m in ("common", "stage1", "pn2_torch", "dataset_refine", "model_refine", "evaluate_cascade", "anchor_resample"):
        sys.modules.pop(m, None)
    os.environ["HUAWEI_DIR"] = os.path.join(pkg, "src")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    for m in [m for m in sys.modules if m.startswith("pointcept")]:
        del sys.modules[m]

    import trimesh
    sys.path.insert(0, pkg)                      # package root: `from src.estimator import ...`
    from src.estimator import LandmarkExtractor  # exactly as the organisers import it
    ext = LandmarkExtractor()
    import pointcept
    assert pkg in os.path.abspath(pointcept.__file__), f"wrong Pointcept in use: {pointcept.__file__}"
    print(f"package {pkg}: {len(ext.refiners)} refiners, device {ext.device}, pointcept from {os.path.relpath(pointcept.__file__, pkg)}")
    mesh_path = lambda sid: files[sid][0]
    landmark_path = lambda sid, s: files[sid][1][s]

    errs = []
    t0 = time.time()
    for i, sid in enumerate(subjects):
        mesh = trimesh.load(mesh_path(sid), process=False)
        t1 = time.time()
        left, right = ext.extract(mesh)
        for side, pred in (("left", left), ("right", right)):
            gt = load_landmarks(landmark_path(sid, side))
            errs.append(np.linalg.norm(pred - gt, axis=1).mean())
        print(f"  [{i+1}/{len(subjects)}] {sid}  L={errs[-2]:.3f} R={errs[-1]:.3f}  ({time.time()-t1:.1f}s)", flush=True)
    med = np.mean(errs)
    print(f"\nMED over {len(errs)} ears: {med:.3f} mm   ({(time.time()-t0)/len(subjects):.1f} s per subject)")
    with open(os.path.join(pkg, "CHECK_RESULT.txt"), "w") as f:
        f.write(f"Packaged LandmarkExtractor run end-to-end (trimesh in, landmarks out) on our 15 held-out subjects:\n"
                f"mean landmark error {med:.3f} mm over {len(errs)} ears, {(time.time()-t0)/len(subjects):.1f} s per subject "
                f"on one GPU, {len(ext.refiners)} refiners.\n"
                f"Note: this is a plumbing check of the shipped package. Members trained on all 200 subjects have seen "
                f"these 15, so the number is optimistic; the honest figures are in the technical report "
                f"(5-fold cross-validation, and test-split results of fold models only).\n")


if __name__ == "__main__":
    main()
