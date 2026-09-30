# Snapshot of the resubmitted package (code and documents only)

This folder is the content of `ARK-X_30-09-2026.zip`, resubmitted on 30 Sep 2026,
without the model checkpoints (`src/weights/*/best_model.pt`, about 1.1 GB, identical
to the 29-09 submission and not stored in git).

Versus `submission_29-09-2026/` exactly three files differ:

- `src/estimator.py` — `anchor_apply(..., tail=True)`: the inner-helix tail rule of the
  landmark definition is enabled.
- `src/anchor_resample.py` — spline arc-length table at 4000 samples with linear
  interpolation (`point_at`) instead of nearest-of-400.
- `README.md` — a paragraph documenting the change and its measurement.

Measured on 370 out-of-fold ears of the five fold refiners (see `cascade/postproc_search.py`
and `eval_cv/`): 1.0624 -> 1.0566 mm; on the 15-subject test split with the full
ensemble: 0.7063 -> 0.7026 mm. `cascade/factorial.py` has the alone / combined comparison.
