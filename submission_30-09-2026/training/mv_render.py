"""
mv_render.py

Orthographic depth + normal renders of an ear crop from several viewpoints,
and the inverse (pixel + rendered depth -> 3D). Pure numpy, no rasteriser.

Frame: the refiner's normalised crop frame (box centre at the origin,
1 unit = 40 mm, canonical left ear, +Y = away from the head). A view is a
rotation R applied to the points; the camera then looks along -Y of the
rotated frame, image u = x', image v = -z', depth = y' (largest y' wins,
i.e. the surface nearest the camera).

Default views: side, yaw +-30 deg (about Z), pitch +-25 deg (about X).
"""

import numpy as np

# image geometry: 320 x 256 px at 0.3125 mm/px covers 100 x 80 mm (z x x)
IMG_H, IMG_W = 320, 256
PX_UNITS = 0.3125 / 40.0            # pixel size in normalised units
U0 = -IMG_W / 2 * PX_UNITS          # x' at pixel column 0
V0 = -IMG_H / 2 * PX_UNITS          # -z' at pixel row 0
N_CHANNELS = 5                      # depth, mask, nx, ny, nz (view frame)

DEFAULT_VIEWS = ((0.0, 0.0), (30.0, 0.0), (-30.0, 0.0), (0.0, 25.0), (0.0, -25.0))


def view_matrix(yaw_deg, pitch_deg):
    y, p = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    cz, sz, cx, sx = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    return (Rx @ Rz).astype(np.float32)


def project(xyz_view):
    """(N,3) view-frame -> pixel (u, v) float, depth."""
    u = (xyz_view[:, 0] - U0) / PX_UNITS
    v = (-xyz_view[:, 2] - V0) / PX_UNITS
    return u, v, xyz_view[:, 1]


def unproject(u, v, depth):
    """pixel (u, v), depth -> (…,3) view-frame coordinates."""
    x = u * PX_UNITS + U0
    z = -(v * PX_UNITS + V0)
    return np.stack([x, depth, z], axis=-1)


def render_view(points, R, splat=1):
    """
    points: (N, >=6) normalised crop, cols 0:3 xyz, 3:6 normals.
    Returns image (5, H, W) float32: depth (0 where empty), mask, normals in
    the view frame; plus the raw depth map (H, W) with NaN where empty.
    """
    xyz = points[:, :3] @ R.T
    nrm = points[:, 3:6] @ R.T
    u, v, d = project(xyz)
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    order = np.argsort(d)                      # ascending: farthest first, nearest written last
    ui, vi, d, nrm = ui[order], vi[order], d[order], nrm[order]

    depth = np.full((IMG_H, IMG_W), np.nan, dtype=np.float32)
    normal = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
    # splat neighbours first, centre last, so the centre pixel keeps its own point
    offsets = [(dy, dx) for dy in range(-splat, splat + 1) for dx in range(-splat, splat + 1) if (dy, dx) != (0, 0)]
    offsets.append((0, 0))
    for dy, dx in offsets:
        yy, xx = vi + dy, ui + dx
        ok = (yy >= 0) & (yy < IMG_H) & (xx >= 0) & (xx < IMG_W)
        depth[yy[ok], xx[ok]] = d[ok]
        normal[yy[ok], xx[ok]] = nrm[ok]

    mask = np.isfinite(depth)
    dep = np.where(mask, depth, 0.0).astype(np.float32)
    if mask.any():
        dep = np.where(mask, dep - np.median(dep[mask]), 0.0)      # centre the depth range
    img = np.concatenate([dep[None], mask[None].astype(np.float32), normal.transpose(2, 0, 1)], axis=0)
    return img.astype(np.float32), depth


def project_landmarks(lm, R, depth_map, tol=1.5 / 40.0):
    """
    lm (85,3) normalised -> pixel targets (85,2) and visibility (85,) bool.
    A landmark is visible in a view when the rendered surface at its pixel
    is within `tol` of its own depth (i.e. it is not occluded).
    """
    xyz = lm @ R.T
    u, v, d = project(xyz)
    ui, vi = np.clip(np.rint(u).astype(int), 0, IMG_W - 1), np.clip(np.rint(v).astype(int), 0, IMG_H - 1)
    rd = depth_map[vi, ui]
    inside = (u >= 0) & (u <= IMG_W - 1) & (v >= 0) & (v <= IMG_H - 1)
    vis = inside & np.isfinite(rd) & (np.abs(rd - d) < tol)
    return np.stack([u, v], axis=1).astype(np.float32), vis


def sample_depth(depth_map, u, v, radius=2):
    """Nearest valid rendered depth around (u, v), NaN if none. u, v arrays."""
    out = np.full(len(u), np.nan, dtype=np.float32)
    for i, (uu, vv) in enumerate(zip(u, v)):
        cu, cv = int(np.rint(uu)), int(np.rint(vv))
        y0, y1 = max(0, cv - radius), min(IMG_H, cv + radius + 1)
        x0, x1 = max(0, cu - radius), min(IMG_W, cu + radius + 1)
        patch = depth_map[y0:y1, x0:x1]
        ok = np.isfinite(patch)
        if not ok.any():
            continue
        ys, xs = np.nonzero(ok)
        dist = (ys + y0 - vv) ** 2 + (xs + x0 - uu) ** 2
        j = int(np.argmin(dist))
        out[i] = patch[ys[j], xs[j]]
    return out


def lift_to_3d(uv, depth_map, R):
    """pixels (85,2) + rendered depth -> (85,3) in the crop frame; NaN rows where no depth."""
    d = sample_depth(depth_map, uv[:, 0], uv[:, 1])
    p_view = unproject(uv[:, 0], uv[:, 1], d)
    return p_view @ R                         # R^-1 = R^T, applied as v @ R
