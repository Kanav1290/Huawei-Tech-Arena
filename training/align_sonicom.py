"""
align_sonicom.py

Brings raw SONICOM 3D scans (scanner frame, head + torso, ~7M vertices)
into the challenge's head-centred frame so they can be pseudo-labelled.

Method: global registration (FPFH features + RANSAC, no initial guess
needed) of the raw scan onto a TEMPLATE head that is already in the target
frame, followed by point-to-plane ICP. The template is any aligned
SONICOM head (SYNTHETIC_HRTF/*_preprocessed.stl); different people differ
by a few mm, which the landmark pipeline tolerates (stage-1 box pad 5 mm,
training crop jitter 5 mm).

Validation mode (--check): for subjects that ALSO have their own aligned
mesh, registers the raw scan to a DIFFERENT subject's template and reports
the distance to the subject's own aligned mesh in the ear regions.

    python align_sonicom.py --check --template ../Data/external/sonicom/aligned/P0309/SYNTHETIC_HRTF/P0309_preprocessed.stl \
        --raw "../Data/external/sonicom/raw/P03*/P03*.stl" --aligned_dir ../Data/external/sonicom/aligned
    python align_sonicom.py --template <...> --raw "../Data/external/sonicom/raw/*/*.stl" --out ../Data/external/sonicom/aligned_auto
"""

import os
import glob
import argparse
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from common import STAGE1_BOX_MIN, STAGE1_BOX_MAX

VOX_GLOBAL = 4.0     # mm, for FPFH / RANSAC
VOX_FINE = 1.5       # mm, for ICP


def read_points(path):
    m = o3d.io.read_triangle_mesh(path)
    v = np.asarray(m.vertices)
    v = np.unique(v.round(3), axis=0)              # STL stores every triangle corner separately
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v))
    return pc


def read_mesh(path):
    m = o3d.io.read_triangle_mesh(path)
    m.remove_duplicated_vertices(); m.remove_degenerate_triangles(); m.remove_duplicated_triangles()
    return m


def prep(pc, vox):
    d = pc.voxel_down_sample(vox)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 3, max_nn=40))
    f = o3d.pipelines.registration.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 6, max_nn=100))
    return d, f


def head_only(pc, extent_mm=260.0):
    """Keep the part of a raw scan near its top along the scan's dominant vertical axis (heads sit above torsos)."""
    v = np.asarray(pc.points)
    # the vertical axis is the one along which the scan is longest
    axis = int(np.argmax(np.ptp(v, axis=0)))
    keep = v[:, axis] > v[:, axis].max() - extent_mm
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v[keep]))


def register(raw_pc, tmpl_pc, seed=0):
    o3d.utility.random.seed(seed)
    src_d, src_f = prep(raw_pc, VOX_GLOBAL)
    tgt_d, tgt_f = prep(tmpl_pc, VOX_GLOBAL)
    best = None
    for k in range(3):                                  # RANSAC is stochastic: keep the best of a few runs
        r = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_d, tgt_d, src_f, tgt_f, True, VOX_GLOBAL * 1.5,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(VOX_GLOBAL * 1.5)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(400000, 0.999))
        if best is None or r.fitness > best.fitness:
            best = r
    src_i = raw_pc.voxel_down_sample(VOX_FINE); src_i.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6, max_nn=30))
    tgt_i = tmpl_pc.voxel_down_sample(VOX_FINE); tgt_i.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6, max_nn=30))
    icp = o3d.pipelines.registration.registration_icp(
        src_i, tgt_i, 4.0, best.transformation, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
    return icp.transformation, best.fitness, icp.fitness, icp.inlier_rmse


def ear_distance(v_moved, v_ref):
    """Median nearest distance of the moved scan's ear-box points to the reference, both ears."""
    out = []
    tree = cKDTree(v_ref)
    for sign in (1, -1):
        m = v_moved.copy(); m[:, 1] *= sign
        inside = np.all((m >= STAGE1_BOX_MIN) & (m <= STAGE1_BOX_MAX), axis=1)
        if inside.sum() < 500:
            out.append(np.nan); continue
        d, _ = tree.query(v_moved[inside])
        out.append(float(np.median(d)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="an aligned SONICOM head (SYNTHETIC_HRTF/*_preprocessed.stl)")
    ap.add_argument("--raw", required=True, help="glob of raw 3DSCAN/*.stl files")
    ap.add_argument("--out", default=None, help="write aligned meshes (PLY, mm) here")
    ap.add_argument("--check", action="store_true", help="validate against each subject's own aligned mesh")
    ap.add_argument("--aligned_dir", default="../Data/external/sonicom/aligned")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th file starting at i (for parallel jobs)")
    ap.add_argument("--spacing", type=float, default=0.5, help="resample the aligned head to this vertex spacing (mm)")
    args = ap.parse_args()

    tmpl = read_points(args.template)
    tmpl_id = os.path.basename(args.template).split("_")[0]
    tv = np.asarray(tmpl.points)
    head_lo, head_hi = tv.min(0) - 30.0, tv.max(0) + 30.0        # crop box for the output: template head + 30 mm
    i, n = map(int, args.shard.split("/"))
    files = sorted(glob.glob(args.raw))[i::n]
    print(f"template {tmpl_id}: {len(tmpl.points)} pts; {len(files)} raw scans (shard {args.shard})", flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for path in files:
        sid = os.path.basename(path).split(".")[0].split("_")[0]
        if args.out and os.path.exists(os.path.join(args.out, f"{sid}.ply")):
            print(f"{sid}: already done", flush=True); continue
        mesh = read_mesh(path)
        raw = o3d.geometry.PointCloud(mesh.vertices)
        raw_head = head_only(raw)
        T, fit_g, fit_i, rmse = register(raw_head, tmpl)
        moved = (np.asarray(raw.points) @ T[:3, :3].T) + T[:3, 3]
        line = f"{sid}: global fitness {fit_g:.3f}  icp fitness {fit_i:.3f} rmse {rmse:.2f} mm"
        if args.check:
            own = sorted(glob.glob(os.path.join(args.aligned_dir, sid, "SYNTHETIC_HRTF", f"{sid}_preprocessed.stl")))
            if own and sid != tmpl_id:
                ref = np.asarray(read_points(own[0]).points)
                dl, dr = ear_distance(moved, ref)
                line += f"  | vs own aligned mesh: left ear median {dl:.2f} mm, right ear {dr:.2f} mm"
            elif sid == tmpl_id:
                line += "  | (is the template)"
        if args.out:
            mesh.transform(T)
            # keep the head only and bring the ~7M-vertex scan to the challenge's ~0.5 mm spacing
            bbox = o3d.geometry.AxisAlignedBoundingBox(head_lo, head_hi)
            head = mesh.crop(bbox)
            head = head.simplify_vertex_clustering(voxel_size=args.spacing)
            head.remove_unreferenced_vertices()
            o3d.io.write_triangle_mesh(os.path.join(args.out, f"{sid}.ply"), head, write_ascii=False)
            line += f"  -> {len(head.vertices)} verts written"
        print(line, flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
