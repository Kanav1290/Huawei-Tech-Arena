"""
torch_scatter_fallback.py

Pure-PyTorch stand-in for the `torch_scatter` functions that Point
Transformer V3 uses. `torch_scatter` ships no universal wheel: a build for
one PyTorch version fails to load with another ("undefined symbol"), which
we hit in a clean environment. estimator.py tries the real package first
and falls back to this module, so the extractor runs on any PyTorch >= 2.1.

Only the reductions needed here are implemented ("sum", "mean", "max",
"min"); shapes follow torch_scatter: `src` is reduced along dim 0 by
`indptr` (segment_csr) or along `dim` by `index` (scatter).
"""

import torch

_REDUCE = {"sum": "sum", "add": "sum", "mean": "mean", "max": "amax", "min": "amin"}


def segment_csr(src, indptr, out=None, reduce="sum"):
    """Reduce consecutive rows of `src` into segments given by CSR pointers `indptr` (1-D, long)."""
    indptr = indptr.reshape(-1).to(torch.long)
    res = torch.segment_reduce(src, _REDUCE[reduce], offsets=indptr, axis=0, unsafe=True)
    # empty segments come back as 0 / nan / -inf depending on the op; torch_scatter returns 0
    if reduce in ("mean", "max", "min"):
        empty = (indptr[1:] - indptr[:-1]) == 0
        if bool(empty.any()):
            res[empty] = 0
    if out is not None:
        out.copy_(res)
        return out
    return res


def gather_csr(src, indptr, out=None):
    """Inverse of segment_csr: repeat each segment's row for every element of the segment."""
    indptr = indptr.reshape(-1).to(torch.long)
    res = torch.repeat_interleave(src, indptr[1:] - indptr[:-1], dim=0)
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    """Scatter-reduce `src` along `dim` by `index` (broadcast over the other dims)."""
    index = index.to(torch.long)
    if index.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape).expand_as(src)
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    res = torch.zeros(shape, dtype=src.dtype, device=src.device)
    res.scatter_reduce_(dim, index, src, reduce=_REDUCE[reduce], include_self=False)
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter_sum(src, index, dim=0, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


scatter_add = scatter_sum


def scatter_mean(src, index, dim=0, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


def _scatter_arg(src, index, dim, dim_size, reduce):
    res = scatter(src, index, dim, None, dim_size, reduce)
    idx = index.to(torch.long)
    if idx.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim(); shape[dim] = -1
        idx = idx.view(shape).expand_as(src)
    hit = src == torch.gather(res, dim, idx)
    pos = torch.arange(src.shape[dim], device=src.device).view([-1 if d == dim else 1 for d in range(src.dim())]).expand_as(src)
    arg = torch.full_like(res, src.shape[dim], dtype=torch.long)
    arg.scatter_reduce_(dim, idx, torch.where(hit, pos, torch.full_like(pos, src.shape[dim])), reduce="amin", include_self=True)
    return res, arg


def scatter_max(src, index, dim=0, out=None, dim_size=None):
    return _scatter_arg(src, index, dim, dim_size, "max")


def scatter_min(src, index, dim=0, out=None, dim_size=None):
    return _scatter_arg(src, index, dim, dim_size, "min")


def scatter_softmax(src, index, dim=0, dim_size=None):
    idx = index.to(torch.long)
    mx, _ = scatter_max(src, idx, dim, None, dim_size)
    g = idx
    if g.dim() == 1 and src.dim() > 1:
        shape = [1] * src.dim(); shape[dim] = -1
        g = g.view(shape).expand_as(src)
    e = torch.exp(src - torch.gather(mx, dim, g))
    s = scatter_sum(e, idx, dim, None, dim_size)
    return e / torch.gather(s, dim, g).clamp_min(1e-16)
