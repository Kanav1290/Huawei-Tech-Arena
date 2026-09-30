"""
package_submission.py

Builds the challenge submission folder (and zip) in the layout the
organisers expect:

    <out>/
      src/estimator.py              entry point: src.estimator.LandmarkExtractor
      src/*.py                      inference code
      src/weights/stage1/, src/weights/refiner_NN/
      src/Pointcept/pointcept/      PTv3 source
      training/                     all training / evaluation scripts
      requirements.txt  README.md  TECHNICAL_REPORT.md  manifest.json

Checkpoints are re-saved without optimiser state (~460 MB -> ~150 MB each).

    python package_submission.py --out ~/Huawei/submission \
        --stage1 ../runs_cascade/<stage1 run> --refiners ../runs_cascade/<run> ... --zip
"""

import os
import glob
import json
import shutil
import argparse
from pathlib import Path

import torch

INFERENCE = ["estimator.py", "common.py", "stage1.py", "pn2_torch.py", "dataset_refine.py",
             "model_refine.py", "evaluate_cascade.py", "anchor_resample.py"]
KEEP = ("epoch", "model_state", "val_med", "args")

REQUIREMENTS = """# Core
numpy
scipy
trimesh
open3d>=0.17
torch>=2.1
timm
addict
# Sparse convolution for Point Transformer V3 -- choose the build matching the machine's CUDA
# (spconv-cu118 / spconv-cu120 / spconv-cu121 / spconv-cu124 / spconv-cu126)
spconv-cu126
# torch-scatter: prebuilt wheels at https://data.pyg.org/whl/  e.g.
#   pip install torch-scatter -f https://data.pyg.org/whl/torch-<torch version>+<cuda>.html
torch-scatter
# Optional: compiled PointNet++ ops for stage 1. If this fails to build, stage 1
# automatically uses the pure-PyTorch port in src/pn2_torch.py.
# git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib
"""


MINIMAL_MODELS_INIT = '''"""
Trimmed model registry for the submission: only Point Transformer V3 is
imported. Pointcept's full __init__ imports every backbone, several of which
need compiled extensions (pointops, ocnn, Swin3D) that are not required here.
"""
from .builder import build_model, MODELS
from .point_transformer_v3 import *
'''

HOOKBASE_PATCH = ('from pointcept.engines.hooks import HookBase',
                  'try:\n    from pointcept.engines.hooks import HookBase\n'
                  'except ImportError:      # pointcept.engines (trainer, hooks, wandb, ...) is not part of this package\n'
                  '    class HookBase:      # base class only; its hook methods are never called at inference\n'
                  '        pass')


def patch_pointcept(pc_dst):
    """Make the shipped Pointcept copy importable without pointcept.engines / datasets or compiled extras."""
    models = Path(pc_dst) / "models"
    (models / "__init__.py").write_text(MINIMAL_MODELS_INIT)
    mod = models / "modules.py"
    txt = mod.read_text()
    if HOOKBASE_PATCH[1] not in txt:
        assert HOOKBASE_PATCH[0] in txt, "modules.py changed: HookBase import not found"
        mod.write_text(txt.replace(HOOKBASE_PATCH[0], HOOKBASE_PATCH[1], 1))
    assert "class HookBase" in mod.read_text(), "HookBase fallback patch failed"
    for sub in ("engines", "datasets", "utils/visualization.py"):
        p = Path(pc_dst) / sub
        if p.is_dir():
            shutil.rmtree(p)
        elif p.is_file():
            p.unlink()
    print("Pointcept trimmed: models/__init__ -> PTv3 only, HookBase fallback, engines/datasets removed")


def strip_ckpt(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    torch.save({k: ck[k] for k in KEEP if k in ck}, dst)
    return os.path.getsize(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage1", default=None)
    ap.add_argument("--refiners", nargs="*", default=[])
    ap.add_argument("--pointcept", default=os.path.expanduser("~/Huawei/Pointcept"))
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--team", default="TEAMNAME", help="team name used in the zip file name")
    ap.add_argument("--docs_only", action="store_true",
                    help="keep the existing src/ and training/; only (re)write README, report, requirements, manifest")
    ap.add_argument("--patch_pointcept_only", action="store_true",
                    help="only re-copy and trim src/Pointcept inside an existing package (fix for a shipped package)")
    args = ap.parse_args()
    if args.patch_pointcept_only:
        out = Path(os.path.expanduser(args.out))
        dst = out / "src" / "Pointcept" / "pointcept"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(Path(os.path.expanduser(args.pointcept)) / "pointcept", dst,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "*.so"))
        patch_pointcept(dst)
        return

    here = Path(__file__).resolve().parent
    out = Path(os.path.expanduser(args.out))
    manifest = {"stage1": str(Path(os.path.expanduser(args.stage1)).resolve()),
                "refiners": [str(Path(os.path.expanduser(r)).resolve()) for r in args.refiners]}
    if args.docs_only:
        write_docs(here, out, manifest)
        finish(out, args)
        return
    if out.exists():
        shutil.rmtree(out)
    src = out / "src"
    (src / "weights").mkdir(parents=True)
    (src / "__init__.py").write_text("")

    for f in INFERENCE:
        shutil.copy2(here / f, src / f)

    total = 0
    d = src / "weights" / "stage1"; d.mkdir()
    total += strip_ckpt(Path(args.stage1) / "best_model.pt", d / "best_model.pt")
    shutil.copy2(Path(args.stage1) / "config.json", d / "config.json")
    for i, r in enumerate(args.refiners):
        r = Path(os.path.expanduser(r))
        d = src / "weights" / f"refiner_{i:02d}"; d.mkdir()
        total += strip_ckpt(r / "best_model.pt", d / "best_model.pt")
        shutil.copy2(r / "config.json", d / "config.json")
        print(f"refiner_{i:02d} <- {r.name}")

    pc = Path(os.path.expanduser(args.pointcept)) / "pointcept"
    if pc.is_dir():
        shutil.copytree(pc, src / "Pointcept" / "pointcept",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "*.so"))
        patch_pointcept(src / "Pointcept" / "pointcept")
        print("Pointcept source included")
    else:
        print(f"WARNING: {pc} not found; the evaluation environment must provide `pointcept`")

    # training code: every script in this directory, plus its README
    tr = out / "training"; tr.mkdir()
    for f in glob.glob(str(here / "*.py")) + glob.glob(str(here / "*.sh")) + [str(here / "README.md")]:
        shutil.copy2(f, tr / Path(f).name)

    print(f"weights {total/1e9:.2f} GB   refiners {len(args.refiners)}")
    write_docs(here, out, manifest)
    finish(out, args)


def write_docs(here, out, manifest):
    """Root-level files: README, technical report, requirements, manifest of source runs."""
    docs = here / "submission_docs"
    for name in ("README.md", "TECHNICAL_REPORT.md"):
        if (docs / name).exists():
            shutil.copy2(docs / name, out / name)
        else:
            print(f"WARNING: {docs / name} missing, not included")
    (out / "requirements.txt").write_text(REQUIREMENTS)
    json.dump(manifest, open(out / "manifest.json", "w"), indent=2)


def finish(out, args):
    print(f"\npackage: {out}")
    for p in sorted(out.iterdir()):
        print("  ", p.name)
    if args.zip:
        # Challenge rules: one zip named TeamName_DD-MM-YYYY.zip with src/ at its root.
        import datetime
        name = f"{args.team}_{datetime.date.today():%d-%m-%Y}"
        z = shutil.make_archive(str(out.parent / name), "zip", root_dir=out, base_dir=".")
        print(f"zip: {z}  {os.path.getsize(z)/1e9:.2f} GB")


if __name__ == "__main__":
    main()
