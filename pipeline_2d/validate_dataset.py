from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract
from pipeline_2d.prediction_io import pixels_to_xz_mm


REQUIRED_KEYS = {
    "subject_id",
    "side",
    "split",
    "image",
    "landmark_pixels",
    "landmark_pixels_normalized",
    "landmark_xz_mm",
    "landmarks_xyz_mm",
    "cropped_vertex_count",
    "contract_version",
}


def validate_dataset(root: str | Path) -> dict:
    root = Path(root)
    contract = ProjectionDatasetContract.load_json(root / "contract.json")
    with (root / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    expected_paths = {
        root
        / record["split"]
        / f"{record['subject_id']}_{record['side']}.npz"
        for record in manifest["records"]
    }
    actual_paths = {
        path
        for split in ("train", "val", "test")
        for path in (root / split).glob("*.npz")
    }
    if expected_paths != actual_paths:
        missing = sorted(str(path) for path in expected_paths - actual_paths)[:5]
        unexpected = sorted(str(path) for path in actual_paths - expected_paths)[:5]
        raise ValueError(
            f"generated files disagree with manifest; missing={missing}, "
            f"unexpected={unexpected}"
        )
    height, width = contract.image_size
    pixel_scale = np.array([width - 1, height - 1], dtype=np.float32)
    counts = {}
    maximum_back_projection_error = 0.0
    valid_fractions = []

    for split in ("train", "val", "test"):
        paths = sorted((root / split).glob("*.npz"))
        if not paths:
            raise ValueError(f"no samples found for split {split!r}")
        counts[split] = len(paths)
        if counts[split] != int(manifest["counts"][split]):
            raise ValueError(f"sample count disagrees with manifest for {split!r}")
        for path in paths:
            with np.load(path, allow_pickle=False) as sample:
                missing = REQUIRED_KEYS.difference(sample.files)
                if missing:
                    raise ValueError(f"{path} is missing keys: {sorted(missing)}")
                image = sample["image"]
                pixels = sample["landmark_pixels"]
                normalized = sample["landmark_pixels_normalized"]
                xz_mm = sample["landmark_xz_mm"]
                xyz_mm = sample["landmarks_xyz_mm"]
                expected_stem = f"{sample['subject_id'].item()}_{sample['side'].item()}"
                if path.stem != expected_stem:
                    raise ValueError(f"sample metadata does not match filename: {path}")
                if sample["split"].item() != split:
                    raise ValueError(f"sample split does not match directory: {path}")
                if int(sample["contract_version"].item()) != contract.schema_version:
                    raise ValueError(f"contract version mismatch: {path}")
                if image.shape != (2, height, width):
                    raise ValueError(f"invalid image shape {image.shape}: {path}")
                if pixels.shape != (contract.landmark_count, 2):
                    raise ValueError(f"invalid landmark pixel shape {pixels.shape}: {path}")
                if normalized.shape != pixels.shape or xz_mm.shape != pixels.shape:
                    raise ValueError(f"invalid 2D landmark metadata shape: {path}")
                if xyz_mm.shape != (contract.landmark_count, 3):
                    raise ValueError(f"invalid 3D landmark shape {xyz_mm.shape}: {path}")
                for key in REQUIRED_KEYS.difference(
                    {"subject_id", "side", "split"}
                ):
                    if not np.isfinite(sample[key]).all():
                        raise ValueError(f"{key} contains non-finite values: {path}")
                if not np.isin(image[1], (0.0, 1.0)).all():
                    raise ValueError(f"valid mask is not binary: {path}")
                if not ((pixels >= 0.0) & (pixels <= pixel_scale)).all():
                    raise ValueError(f"landmark pixels are outside the image: {path}")
                if not np.allclose(normalized, pixels / pixel_scale, atol=1e-6):
                    raise ValueError(f"normalized landmarks disagree with pixels: {path}")
                reconstructed = pixels_to_xz_mm(pixels, contract)
                error = np.linalg.norm(reconstructed - xz_mm, axis=1)
                maximum_back_projection_error = max(
                    maximum_back_projection_error,
                    float(error.max()),
                )
                if error.max() > 1e-4:
                    raise ValueError(f"pixel-to-X/Z back-projection mismatch: {path}")
                valid_fractions.append(float(image[1].mean()))

    return {
        "schema_version": contract.schema_version,
        "counts": counts,
        "total_samples": sum(counts.values()),
        "max_xz_back_projection_error_mm": maximum_back_projection_error,
        "valid_pixel_fraction": {
            "min": float(np.min(valid_fractions)),
            "mean": float(np.mean(valid_fractions)),
            "max": float(np.max(valid_fractions)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate every generated 2D sample.")
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    summary = validate_dataset(args.data_root)
    output = args.output or args.data_root / "validation_summary.json"
    with output.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Validation summary: {output}")


if __name__ == "__main__":
    main()
