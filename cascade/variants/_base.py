"""
Plug-in interface for post-processing variants scored by postproc_search.py.

A variant module in this directory exports

    VARIANTS = [Variant(name, fit, apply, needs_mesh=False), ...]

    fit(folds)          folds: list[Fold] for the folds NOT being scored, WITH ground truth
                        (fold.G is (n, 85, 3)). Return any params object, or None.
    apply(fold, params) fold: Fold for the fold being scored, fold.G is ALWAYS None.
                        Return (n, 85, 3) float64 predictions, canonical frame, mm.

Fold fields (all canonical left-ear frame, mm, indexed by ear):
    keys  list of (subject_id, side)
    P     (n, 85, 3) raw stage-2 ensemble output, BEFORE anchor re-spacing
    S     (n, 85, 3) same, snapped to the nearest mesh-surface point
    G     (n, 85, 3) ground truth, or None inside apply()

The shipped estimator does: out = anchor_resample.apply(P). Every variant is
compared against that. Helpers below cover the common needs. Meshes are
available locally through mesh(sid) (original frame; use to_canonical /
from_canonical from common.py to convert).
"""

import os
import sys
from collections import namedtuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CASCADE = os.path.dirname(_HERE)
if _CASCADE not in sys.path:
    sys.path.insert(0, _CASCADE)
# repo root holds Data -> data (mesh/, landmarks/) so common.py resolves paths
os.environ.setdefault("HUAWEI_DIR", os.path.dirname(_CASCADE))

from common import CONTOUR_SLICES, N_LM, mesh_path, to_canonical, from_canonical   # noqa: E402
import anchor_resample as ar                                                         # noqa: E402

Fold = namedtuple("Fold", "keys P S G")

ANCHORS = ar.ANCHORS                      # {contour: [anchor landmark indices]}
ANCHOR_IDX = ar.ANCHOR_IDX                # sorted list of the 14 anchor indices
INTERIOR_ANCHORS = {c: a[1:-1] for c, a in ANCHORS.items()}
TAIL_IDX = list(range(65, 75))            # inner-helix continuation, worst landmarks
CONTOURS = CONTOUR_SLICES                 # {name: slice}


class Variant:
    def __init__(self, name, fit=None, apply=None, needs_mesh=False, description=""):
        self.name = name
        self.fit = fit or (lambda folds: None)
        self.apply = apply
        self.needs_mesh = needs_mesh
        self.description = description


# ------------------------------------------------------------------ #
# helpers                                                              #
# ------------------------------------------------------------------ #
def respace(P):
    """Shipped post-processing on a batch: anchor-to-anchor arc-length re-spacing."""
    return np.stack([ar.apply(p) for p in np.asarray(P, dtype=np.float64)])


def base(fold):
    """What the shipped estimator outputs for this fold."""
    return respace(fold.P)


def chord_cum(X, lo, hi):
    """Cumulative chord length along landmarks lo..hi, per ear: (n, hi-lo+1)."""
    d = np.linalg.norm(np.diff(X[:, lo:hi + 1], axis=1), axis=-1)
    return np.concatenate([np.zeros((len(X), 1)), np.cumsum(d, axis=1)], axis=1)


def point_at_fraction(X, lo, hi, frac):
    """Point at arc-length fraction `frac` (n,) along the polyline lo..hi of each ear."""
    cum = chord_cum(X, lo, hi)
    target = frac * cum[:, -1]
    out = np.empty((len(X), 3))
    for n in range(len(X)):
        j = int(np.searchsorted(cum[n], target[n]).clip(1, hi - lo))
        t = (target[n] - cum[n, j - 1]) / max(cum[n, j] - cum[n, j - 1], 1e-6)
        out[n] = (1 - t) * X[n, lo + j - 1] + t * X[n, lo + j]
    return out


def pairs_by_subject(keys):
    """{sid: [ear indices]} so left/right ears of one subject can be combined."""
    by = {}
    for n, (sid, _) in enumerate(keys):
        by.setdefault(sid, []).append(n)
    return by


def per_ear_error(pred, G):
    return np.linalg.norm(pred - G, axis=-1).mean(axis=1)


_MESH_CACHE = {}


def mesh(sid):
    """
    Local mesh access (CPU). Returns dict(verts (N,3) float32, normals (N,3) float32,
    snapper) in the ORIGINAL mesh frame. Cached per subject. Reflect right-ear
    predictions with from_canonical(x, 'right') before querying and to_canonical after.
    """
    if sid not in _MESH_CACHE:
        import open3d as o3d
        from common import SurfaceSnapper
        m = o3d.io.read_triangle_mesh(mesh_path(sid))
        if not m.has_vertex_normals():
            m.compute_vertex_normals()
        _MESH_CACHE[sid] = {
            "verts": np.asarray(m.vertices, dtype=np.float32),
            "normals": np.asarray(m.vertex_normals, dtype=np.float32),
            "snapper": SurfaceSnapper(mesh_path(sid)),
        }
    return _MESH_CACHE[sid]


def snap_canonical(xyz, sid, side):
    """Nearest surface point for canonical-frame landmarks of one ear."""
    m = mesh(sid)
    return to_canonical(m["snapper"](from_canonical(np.asarray(xyz, dtype=np.float32), side)), side).astype(np.float64)
