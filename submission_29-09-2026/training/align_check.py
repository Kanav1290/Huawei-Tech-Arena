import numpy as np, open3d as o3d
from scipy.spatial.transform import Rotation
rng = np.random.default_rng(0)
def load(p, n=300000):
    W = np.asarray(o3d.io.read_triangle_mesh(p).vertices); W = np.unique(W.round(3), axis=0)
    return W[rng.choice(len(W), min(n, len(W)), replace=False)]
for s in ("P0309", "P0311", "P0315"):
    raw = load(f"../Data/external/sonicom/raw/{s}/{s}.stl"); al = load(f"../Data/external/sonicom/aligned/{s}/SYNTHETIC_HRTF/{s}_preprocessed.stl")
    top = raw[raw[:, 2] > raw[:, 2].max() - np.ptp(al[:, 2])]
    T0 = np.eye(4); T0[:3, 3] = al.mean(0) - top.mean(0)
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(top)); tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(al))
    reg = o3d.pipelines.registration.registration_icp(src, tgt, 20.0, T0, o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                                                      o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200))
    T = reg.transformation
    print(f"{s}: fitness {reg.fitness:.3f} rmse {reg.inlier_rmse:.2f} mm  rotation(deg xyz) {Rotation.from_matrix(T[:3,:3]).as_euler('xyz', degrees=True).round(2)}  translation {T[:3,3].round(1)}", flush=True)
