"""
check_package_minimal.py

Simulates the evaluation machine: imports the packaged LandmarkExtractor
with every package that is NOT in requirements.txt blocked (pointops, ocnn,
wandb, cv2, nuscenes, ...). If the package imports any of them, this fails
here instead of on the organisers' machine. Then runs one subject end to end.

    python check_package_minimal.py --package ~/Huawei/submission
"""

import os
import sys
import argparse

# modules that Pointcept's full tree or our code might import but that are NOT in requirements.txt
BLOCKED = ["pointops", "ocnn", "Swin3D", "swin3d", "torchsparse", "wandb", "tensorboardX", "accelerate",
           "cv2", "nuscenes", "waymo_open_dataset", "habitat_sim", "h5py", "plyfile",
           "pointcept.datasets", "pointrope", "flash_attn", "pointnet2_ops", "torch_scatter"]


class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED or any(name.startswith(b + ".") for b in BLOCKED):
            raise ImportError(f"[blocked for the minimal-environment test] {name}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--subject", default=None)
    args = ap.parse_args()
    pkg = os.path.abspath(os.path.expanduser(args.package))

    # data paths from the cluster copy of common.py, taken BEFORE the package is imported
    from common import load_split, mesh_path, landmark_path, load_landmarks
    sid = args.subject or load_split(None)["test"][0]
    mesh_file, lm_files = mesh_path(sid), {s: landmark_path(sid, s) for s in ("left", "right")}

    # now make sure the PACKAGE's own modules and its own Pointcept copy are used, not the cluster's:
    # forget the cascade modules, point HUAWEI_DIR at the package, and drop the cascade dir from sys.path
    for m in ("common", "stage1", "pn2_torch", "dataset_refine", "model_refine", "evaluate_cascade", "anchor_resample"):
        sys.modules.pop(m, None)
    os.environ["HUAWEI_DIR"] = os.path.join(pkg, "src")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]

    # load the libraries that ARE in requirements.txt first (torch probes many optional packages while loading)
    import numpy as np, scipy, trimesh, open3d, torch, timm, spconv  # noqa: F401
    sys.meta_path.insert(0, _Blocker())
    for m in list(sys.modules):
        if m in BLOCKED or any(m.startswith(b + ".") for b in BLOCKED) or m.startswith("pointcept"):
            del sys.modules[m]
    sys.path.insert(0, pkg)
    from src.estimator import LandmarkExtractor
    ext = LandmarkExtractor()
    import pointcept
    assert pkg in os.path.abspath(pointcept.__file__), f"wrong Pointcept in use: {pointcept.__file__}"
    from pointcept.engines.hooks import HookBase   # the import the organisers flagged: must resolve inside the package
    assert pkg in os.path.abspath(sys.modules[HookBase.__module__].__file__), "HookBase not from the package"
    ts = sys.modules.get("torch_scatter")
    print(f"import OK with blocked modules; {len(ext.refiners)} refiners; stage-1 backend {ext.s1_model.backend}; "
          f"pointcept from {os.path.relpath(pointcept.__file__, pkg)}; torch_scatter -> {getattr(ts, '__name__', None)}")
    left, right = ext.extract(trimesh.load(mesh_file, process=False))
    errs = [np.linalg.norm(p - load_landmarks(lm_files[s]), axis=1).mean() for s, p in (("left", left), ("right", right))]
    print(f"{sid}: L={errs[0]:.3f} R={errs[1]:.3f} mm  -> minimal-environment test PASSED")


if __name__ == "__main__":
    main()
