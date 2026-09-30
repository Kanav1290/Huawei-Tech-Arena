"""
Bilateral (left/right) fusion.

Both ears of a subject are two observations of (nearly) the same anatomy, and
both are already in the canonical left-ear frame. The other ear's re-spaced
prediction is rigidly aligned (Kabsch, proper rotation, no scale) onto this
ear and every landmark is moved a fitted fraction toward the aligned
other-ear landmark. Always transported from the ORIGINAL re-spaced other ear,
never from an already-updated one; pairs whose post-alignment disagreement is
grossly large are gated off; ears without a partner fall back to the shipped
baseline. All fitted quantities are a handful of scalars (blend weights and a
gate), fitted on the other folds' ground truth.

Modes
    pair:whole          all-85 alignment, full 3D difference, one beta per class
                        (anchors / interior / tail); @s ships s x fitted betas
    pair:whole:along    same, but only the component along this ear's local tangent
    pair:contour:along  anchors only: interior anchors by blended arc-length
                        fraction, endpoint anchors by along-tangent offset after
                        per-contour alignment; then re-spaced
    pair:tail           inner-helix tail 65-74 from the other ear after a 55-74
                        rigid fit (gated on the 55-64 fit RMS), blended with ours
"""

import numpy as np

from _base import (Variant, respace, base, chord_cum, point_at_fraction,
                   pairs_by_subject, ANCHORS, ANCHOR_IDX, TAIL_IDX, CONTOURS)
import anchor_resample as ar

INTERIOR_IDX = list(ar.INTERIOR_IDX)
_A, _I, _T = np.array(ANCHOR_IDX), np.array(INTERIOR_IDX), np.array(TAIL_IDX)

BETA_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
TAIL_W_GRID = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)
TAIL_RMS_MAX = 2.5          # mm, rigid-fit RMS on 55-64 above which the tail transfer is skipped
GATE_PCT = 99.0             # tau = this percentile of the post-alignment pair residual on training ears
GATE_FIXED = 3.5            # mm, used when too few training pairs to take a percentile


# ------------------------------------------------------------------ #
# geometry                                                             #
# ------------------------------------------------------------------ #
def procrustes_rigid(src, dst):
    """Proper rigid transform (R, t) with R @ src_i + t ~ dst_i (least squares). None if degenerate."""
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    if len(src) < 3 or src.shape != dst.shape or not (np.isfinite(src).all() and np.isfinite(dst).all()):
        return None
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return None
    if S[1] < 1e-9:                                   # rank < 2: rotation not determined
        return None
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0:
        d = 1.0
    Rm = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = md - Rm @ ms
    if not np.isfinite(Rm).all():
        return None
    return Rm, t


def transform(T, X):
    Rm, t = T
    return X @ Rm.T + t


def tangents(X):
    """Unit tangent per landmark (n, 85, 3), taken inside each contour of this ear."""
    out = np.zeros_like(X)
    for sl in CONTOURS.values():
        g = np.gradient(X[:, sl], axis=1)
        out[:, sl] = g / np.linalg.norm(g, axis=-1, keepdims=True).clip(1e-6)
    return out


def _pairs(keys):
    """[(me, ot), (ot, me), ...] for every subject with exactly two ears."""
    out = []
    for idx in pairs_by_subject(keys).values():
        if len(idx) == 2 and idx[0] != idx[1]:
            out.append((idx[0], idx[1]))
            out.append((idx[1], idx[0]))
    return out


_BASE_CACHE = {}


def _base(fold):
    """base(fold), cached per Fold object (fit() is called once per scored fold)."""
    P = np.asarray(fold.P)
    key = (id(P), P.shape, float(P.sum()))         # id alone could be reused after a fold is freed
    if key not in _BASE_CACHE:
        if len(_BASE_CACHE) >= 12:
            _BASE_CACHE.clear()
        _BASE_CACHE[key] = base(fold)
    return _BASE_CACHE[key]


def _respace_modified(R, X, use):
    """Re-space only the ears that were changed; untouched / non-finite ears keep the baseline R."""
    out = R.copy()
    if use.any():
        Y = respace(X[use])
        bad = ~np.isfinite(Y).all(axis=(1, 2))
        Y[bad] = R[use][bad]
        out[use] = Y
    return out


# ------------------------------------------------------------------ #
# whole-ear alignment: D = T(R[ot]) - R[me] per ear                    #
# ------------------------------------------------------------------ #
def _whole_diffs(R, keys, along):
    """
    D (n, 85, 3): aligned other-ear landmark minus mine (zeros for unpaired /
    degenerate ears), g (n,): mean |D| per ear (inf where unpaired), has (n,) bool.
    """
    n = len(R)
    D = np.zeros_like(R)
    g = np.full(n, np.inf)
    has = np.zeros(n, dtype=bool)
    tang = tangents(R) if along else None
    for me, ot in _pairs(keys):
        T = procrustes_rigid(R[ot], R[me])
        if T is None:
            continue
        d = transform(T, R[ot]) - R[me]
        if not np.isfinite(d).all():
            continue
        g[me] = np.linalg.norm(d, axis=-1).mean()       # gate on the full 3D disagreement
        if along:
            d = (d * tang[me]).sum(-1, keepdims=True) * tang[me]
        D[me] = d
        has[me] = True
    return D, g, has


def _gate_tau(gs):
    gs = np.asarray([x for x in gs if np.isfinite(x)])
    if len(gs) < 20:
        return GATE_FIXED
    return float(np.percentile(gs, GATE_PCT))


def _whole_fit(along):
    def fit(folds):
        Rs, Ds, Gs, gs = [], [], [], []
        for f in folds:
            R = _base(f)
            D, g, has = _whole_diffs(R, f.keys, along)
            Rs.append(R[has]); Ds.append(D[has]); Gs.append(f.G[has]); gs.append(g[has])
        if not Rs or sum(len(r) for r in Rs) == 0:
            return {"beta": (0.0, 0.0, 0.0), "tau": GATE_FIXED}
        R, D, G, g = (np.concatenate(x) for x in (Rs, Ds, Gs, gs))
        tau = _gate_tau(g)
        keep = g <= tau
        if not keep.any():
            return {"beta": (0.0, 0.0, 0.0), "tau": tau}
        R, D, G = R[keep], D[keep], G[keep]
        betas = []
        for cls in (_A, _I, _T):
            errs = [np.linalg.norm(R[:, cls] + b * D[:, cls] - G[:, cls], axis=-1).mean() for b in BETA_GRID]
            betas.append(float(BETA_GRID[int(np.argmin(errs))]))
        return {"beta": tuple(betas), "tau": tau}
    return fit


def _whole_apply(along, shrink):
    def apply(fold, params):
        R = _base(fold)
        if params is None:
            return R
        ba, bi, bt = (shrink * b for b in params["beta"])
        if ba == 0.0 and bi == 0.0 and bt == 0.0:
            return R                                   # nothing to blend: exact baseline, no second re-spacing
        tau = params["tau"]
        D, g, has = _whole_diffs(R, fold.keys, along)
        X = R.copy()
        use = has & (g <= tau)
        X[np.ix_(use, _A)] += ba * D[np.ix_(use, _A)]
        X[np.ix_(use, _I)] += bi * D[np.ix_(use, _I)]
        X[np.ix_(use, _T)] += bt * D[np.ix_(use, _T)]
        return _respace_modified(R, X, use)
    return apply


def _whole_variant(along=False, shrink=1.0):
    name = "pair:whole" + (":along" if along else "") + (f"@{shrink}" if shrink != 1.0 else "")
    return Variant(name, _whole_fit(along), _whole_apply(along, shrink),
                   description="other ear rigidly aligned (Kabsch, all 85) and blended in per class"
                               + (" along the local tangent only" if along else "") + ", then re-spaced")


# ------------------------------------------------------------------ #
# per-contour anchors-only along mode                                  #
# ------------------------------------------------------------------ #
def _contour_anchor_moves(R, keys):
    """
    For every paired ear: other ear's arc-length fraction of each interior anchor
    (frac_ot[me][a]), my fraction (frac_me), and the along-tangent endpoint offset
    d_end[me][e] (mm, signed along t = unit(R[me,e]-R[me,nb])) after per-contour
    rigid alignment. Ears absent from the dicts fall back to the baseline.
    """
    frac_me, frac_ot, d_end, t_end = {}, {}, {}, {}
    for me, ot in _pairs(keys):
        fm, fo, de, te = {}, {}, {}, {}
        ok = True
        for cname, anchors in ANCHORS.items():
            lo, hi = anchors[0], anchors[-1]
            cm = chord_cum(R[me:me + 1], lo, hi)[0]
            co = chord_cum(R[ot:ot + 1], lo, hi)[0]
            if cm[-1] < 1e-6 or co[-1] < 1e-6:
                ok = False
                break
            for a in anchors[1:-1]:
                fm[a] = cm[a - lo] / cm[-1]
                fo[a] = co[a - lo] / co[-1]
            T = procrustes_rigid(R[ot, lo:hi + 1], R[me, lo:hi + 1])
            if T is None:
                ok = False
                break
            Q = transform(T, R[ot, lo:hi + 1])
            for e, nb in ((lo, lo + 1), (hi, hi - 1)):
                t = R[me, e] - R[me, nb]
                nt = np.linalg.norm(t)
                if nt < 1e-6:
                    ok = False
                    break
                t = t / nt
                de[e] = float((Q[e - lo] - R[me, e]) @ t)
                te[e] = t
            if not ok:
                break
        if ok and all(np.isfinite(list(fo.values()))) and all(np.isfinite(list(de.values()))):
            frac_me[me], frac_ot[me], d_end[me], t_end[me] = fm, fo, de, te
    return frac_me, frac_ot, d_end, t_end


def _contour_place(R, moves, w_int, w_end, tau):
    frac_me, frac_ot, d_end, t_end = moves
    out = R.copy()
    for me in frac_me:
        # gate: skip pairs with a grossly inconsistent endpoint disagreement
        if max(abs(v) for v in d_end[me].values()) > tau:
            continue
        for cname, anchors in ANCHORS.items():
            lo, hi = anchors[0], anchors[-1]
            for a in anchors[1:-1]:
                f = (1 - w_int) * frac_me[me][a] + w_int * frac_ot[me][a]
                out[me, a] = point_at_fraction(R[me:me + 1], lo, hi, np.array([f]))[0]
            for e in (lo, hi):
                out[me, e] = R[me, e] + w_end * d_end[me][e] * t_end[me][e]
    return out


def _contour_fit(folds):
    Rs, Gs, moves_all, gs = [], [], [], []
    off = 0
    for f in folds:
        R = _base(f)
        mv = _contour_anchor_moves(R, f.keys)
        Rs.append(R); Gs.append(f.G)
        moves_all.append((mv, off))
        gs += [max(abs(v) for v in mv[2][me].values()) for me in mv[0]]
        off += len(R)
    if not Rs:
        return None
    R, G = np.concatenate(Rs), np.concatenate(Gs)
    tau = _gate_tau(gs) if gs else GATE_FIXED
    # merge per-fold move dicts with global ear indices
    merged = ({}, {}, {}, {})
    for (mv, o) in moves_all:
        for k in range(4):
            for me, v in mv[k].items():
                merged[k][me + o] = v
    paired = np.array(sorted(merged[0].keys()), dtype=int)
    if len(paired) == 0:
        return {"w_int": 0.0, "w_end": 0.0, "tau": tau}
    ia = np.array([a for anchors in ANCHORS.values() for a in anchors[1:-1]])
    ea = np.array([a for anchors in ANCHORS.values() for a in (anchors[0], anchors[-1])])

    def err(w_int, w_end, idx):
        X = _contour_place(R, merged, w_int, w_end, tau)
        return np.linalg.norm(X[np.ix_(paired, idx)] - G[np.ix_(paired, idx)], axis=-1).mean()

    w_int = W_GRID[int(np.argmin([err(w, 0.0, ia) for w in W_GRID]))]
    w_end = W_GRID[int(np.argmin([err(w_int, w, ea) for w in W_GRID]))]
    return {"w_int": float(w_int), "w_end": float(w_end), "tau": tau}


def _contour_apply(fold, params):
    R = _base(fold)
    if params is None:
        return R
    moves = _contour_anchor_moves(R, fold.keys)
    if params["w_int"] == 0.0 and params["w_end"] == 0.0:
        return R
    X = _contour_place(R, moves, params["w_int"], params["w_end"], params["tau"])
    use = np.any(np.abs(X - R) > 1e-9, axis=(1, 2))   # fp noise from point_at_fraction must not trigger a re-space
    return _respace_modified(R, X, use)


# ------------------------------------------------------------------ #
# tail transport                                                        #
# ------------------------------------------------------------------ #
def _tail_transport(P, R, keys):
    """Q (n, 11, 3): other ear's 64..74 rigidly transported onto mine (55-74 fit); has (n,)."""
    n = len(R)
    Q = np.zeros((n, 11, 3))
    has = np.zeros(n, dtype=bool)
    for me, ot in _pairs(keys):
        T = procrustes_rigid(R[ot, 55:75], R[me, 55:75])
        if T is None:
            continue
        fit_rms = np.sqrt(((transform(T, R[ot, 55:65]) - R[me, 55:65]) ** 2).sum(-1).mean())
        if not np.isfinite(fit_rms) or fit_rms > TAIL_RMS_MAX:
            continue
        q = transform(T, P[ot, 64:75])
        if not np.isfinite(q).all():
            continue
        Q[me] = q
        has[me] = True
    return Q, has


def _tail_blend(P, R, Q, has, w):
    out = R.copy()
    Z = (1 - w) * P[has, 64:75] + w * Q[has]
    Z[:, 0] = R[has, 64]
    out[np.ix_(np.flatnonzero(has), np.arange(65, 75))] = Z[:, 1:]
    return out


def _tail_fit(folds):
    errs = np.zeros(len(TAIL_W_GRID))
    cnt = 0
    for f in folds:
        P, R = np.asarray(f.P, dtype=np.float64), _base(f)
        Q, has = _tail_transport(P, R, f.keys)
        if not has.any():
            continue
        cnt += int(has.sum())
        for k, w in enumerate(TAIL_W_GRID):
            X = _tail_blend(P, R, Q, has, w)
            errs[k] += np.linalg.norm(X[np.ix_(np.flatnonzero(has), _T)] - f.G[np.ix_(np.flatnonzero(has), _T)], axis=-1).sum()
    if cnt == 0:
        return {"w": 0.0}
    return {"w": float(TAIL_W_GRID[int(np.argmin(errs))])}


def _tail_apply(fold, params):
    P, R = np.asarray(fold.P, dtype=np.float64), _base(fold)
    if params is None:
        return R
    Q, has = _tail_transport(P, R, fold.keys)
    out = _tail_blend(P, R, Q, has, params["w"])
    bad = ~np.isfinite(out).all(axis=(1, 2))
    out[bad] = R[bad]
    return out


VARIANTS = [
    _whole_variant(along=False),
    _whole_variant(along=False, shrink=0.75),
    _whole_variant(along=True),
    Variant("pair:contour:along", _contour_fit, _contour_apply,
            description="anchors only: interior anchors at L/R-blended arc-length fraction, endpoints "
                        "moved along the tangent toward the per-contour-aligned other ear; re-spaced"),
    Variant("pair:tail", _tail_fit, _tail_apply,
            description="inner-helix tail 65-74 blended with the other ear's tail after a 55-74 rigid fit"),
]
