"""
postprocess.py  --  final label-free post-processing of the two ears of one subject.

Called by estimator.py AFTER both ears have been predicted, in the canonical
left-ear frame (mm). Default behaviour is exactly the previous submission:
anchor_resample.apply() on each ear independently. Any validated variant is
added here and must be pure numpy/scipy.

    left, right = apply_pair(left_raw, right_raw, snap=snap_fn)

snap(xyz_canonical, side) -> xyz_canonical projected onto the mesh surface,
or None when no mesh is available (then surface-based steps are skipped).
"""

import numpy as np

from anchor_resample import apply as _anchor_apply

VERSION = "baseline"     # bump when a variant is enabled, so CHECK logs show what shipped


def apply_pair(left, right, snap=None):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return _anchor_apply(left), _anchor_apply(right)
