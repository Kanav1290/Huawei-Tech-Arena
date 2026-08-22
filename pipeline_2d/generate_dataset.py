from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from Example_notebook_data.src.projection_dataset import (
    ProjectionDatasetContract,
    build_projection_manifest,
    save_projection_manifest,
)
from Example_notebook_data.src.projection_dataset_generator import (
    generate_projection_dataset,
)


PROJECT_DIR = Path(os.path.expanduser(os.environ.get("HUAWEI_PROJECT_DIR", "~/Huawei")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute the V1 2.5D ear dataset.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_DIR / "Data")
    parser.add_argument(
        "--split",
        type=Path,
        default=PROJECT_DIR / "checkpoints" / "split.json",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=(
            PROJECT_DIR
            / "Example_notebook_data"
            / "configs"
            / "projection_dataset_contract_v1.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_DIR / "Data" / "processed_2d",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    started = time.time()
    contract = ProjectionDatasetContract.load_json(args.contract)
    records = build_projection_manifest(args.dataset_root, args.split)
    args.output_root.mkdir(parents=True, exist_ok=True)
    contract.save_json(args.output_root / "contract.json")
    save_projection_manifest(records, args.output_root / "manifest.json")
    summary = generate_projection_dataset(
        records,
        args.dataset_root,
        contract,
        args.output_root,
        overwrite=args.overwrite,
    )
    summary.update({
        "total_records": len(records),
        "elapsed_seconds": time.time() - started,
        "dataset_root": str(args.dataset_root),
        "output_root": str(args.output_root),
        "contract_version": contract.schema_version,
    })
    with (args.output_root / "generation_summary.json").open(
        "w", encoding="utf-8"
    ) as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
