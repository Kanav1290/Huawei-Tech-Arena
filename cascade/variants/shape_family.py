"""
Shape-statistics candidates, all fitted on the OTHER folds' ground truth:

  subset_from_rest   predict a landmark subset (inner-helix tail 65-74, or the 14
                     anchors) from the remaining landmarks with PCA + ridge
                     regression on true ear shapes, then blend with the network.
  shape_shrink       project the whole ear onto a PCA subspace of true shapes
                     (centroid-aligned), blend with the prediction.
  size_residual      per-landmark residual regressed on ear-size features
                     (contour lengths, bbox extents) with ridge; subtract.
"""

import numpy as np

from _base import Variant, base, respace, chord_cum, TAIL_IDX, ANCHOR_IDX, CONTOURS


def _centre(X):
    c = X.mean(axis=1, keepdims=True)
    return X - c, c


def _pca(Xflat, k):
    mu = Xflat.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xflat - mu, full_matrices=False)
    return mu, Vt[:k]                                   # (D,), (k, D)


def _ridge(X, Y, lam):
    """Ridge regression with intercept: X (n,p), Y (n,q) -> (W (p,q), b (q,))."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return W, ym - xm @ W


# ------------------------------------------------------------------ #
# subset from the rest of the ear                                      #
# ------------------------------------------------------------------ #
def _subset_variant(name, idx, k=20, lam=1.0, alpha=0.5, source="respaced"):
    idx = np.asarray(idx)
    rest = np.array([i for i in range(85) if i not in set(idx.tolist())])

    def fit(folds):
        G = np.concatenate([f.G for f in folds])
        Gc, _ = _centre(G)
        X = Gc[:, rest].reshape(len(G), -1)
        Y = Gc[:, idx].reshape(len(G), -1)
        mu, V = _pca(X, k)
        Z = (X - mu) @ V.T
        W, b = _ridge(Z, Y, lam)
        return dict(mu=mu, V=V, W=W, b=b)

    def apply(fold, p):
        R = base(fold) if source == "respaced" else np.asarray(fold.P, dtype=np.float64)
        Rc, c = _centre(R)
        X = Rc[:, rest].reshape(len(R), -1)
        Z = (X - p["mu"]) @ p["V"].T
        Yhat = (Z @ p["W"] + p["b"]).reshape(len(R), len(idx), 3) + c
        out = base(fold).copy()
        out[:, idx] = alpha * Yhat + (1 - alpha) * out[:, idx]
        return out

    return Variant(f"{name}:k{k}:a{alpha}", fit, apply,
                   description=f"{len(idx)} landmarks regressed from the other {len(rest)} (PCA{k}+ridge), blend {alpha}")


# ------------------------------------------------------------------ #
# whole-ear shape shrinkage                                            #
# ------------------------------------------------------------------ #
def _shrink_variant(k, alpha, respace_after=True):
    def fit(folds):
        G = np.concatenate([f.G for f in folds])
        Gc, _ = _centre(G)
        mu, V = _pca(Gc.reshape(len(G), -1), k)
        return dict(mu=mu, V=V)

    def apply(fold, p):
        R = base(fold)
        Rc, c = _centre(R)
        X = Rc.reshape(len(R), -1)
        proj = p["mu"] + ((X - p["mu"]) @ p["V"].T) @ p["V"]
        out = (alpha * proj + (1 - alpha) * X).reshape(R.shape) + c
        return respace(out) if respace_after else out

    return Variant(f"shape_shrink:k{k}:a{alpha}", fit, apply,
                   description=f"blend {alpha} toward PCA-{k} reconstruction of the ear shape")


# ------------------------------------------------------------------ #
# residual regressed on ear-size features                              #
# ------------------------------------------------------------------ #
def _size_features(R):
    feats = [np.ones(len(R))]
    for name, sl in CONTOURS.items():
        feats.append(chord_cum(R, sl.start, sl.stop - 1)[:, -1])       # contour arc length
    ext = R.max(axis=1) - R.min(axis=1)                                 # bbox extents (3)
    feats.extend([ext[:, 0], ext[:, 1], ext[:, 2]])
    return np.stack(feats, axis=1)                                      # (n, 8)


def _size_variant(lam, alpha):
    def fit(folds):
        R = np.concatenate([base(f) for f in folds])
        G = np.concatenate([f.G for f in folds])
        X = _size_features(R)
        Y = (R - G).reshape(len(R), -1)
        W, b = _ridge(X[:, 1:], Y, lam)                                 # intercept handled in _ridge
        return dict(W=W, b=b)

    def apply(fold, p):
        R = base(fold)
        X = _size_features(R)[:, 1:]
        resid = (X @ p["W"] + p["b"]).reshape(R.shape)
        return R - alpha * resid

    return Variant(f"size_resid:l{lam}:a{alpha}", fit, apply,
                   description="per-landmark residual predicted from contour lengths + bbox, subtracted")


VARIANTS = [
    _subset_variant("tail_from_rest", TAIL_IDX, k=20, lam=1.0, alpha=0.5),
    _subset_variant("tail_from_rest", TAIL_IDX, k=20, lam=1.0, alpha=1.0),
    _subset_variant("tail_from_rest", TAIL_IDX, k=40, lam=1.0, alpha=0.5),
    _subset_variant("anchors_from_rest", ANCHOR_IDX, k=20, lam=1.0, alpha=0.3),
    _shrink_variant(20, 0.3),
    _shrink_variant(40, 0.3),
    _shrink_variant(40, 0.6),
    _size_variant(10.0, 0.5),
    _size_variant(10.0, 1.0),
    _size_variant(100.0, 1.0),
]
