"""
Auto-imported at interpreter start when this directory is on PYTHONPATH.
Same guard as src/estimator.py:32-39, applied to every cascade script so
Pointcept's PTv3 can import `torch_scatter` even when no matching wheel
exists for this torch build (the pure-PyTorch fallback gives the same results).
"""
import sys

try:
    import torch_scatter  # noqa: F401
except Exception:
    try:
        import torch_scatter_fallback as _fb
        sys.modules["torch_scatter"] = _fb
    except Exception:
        pass
