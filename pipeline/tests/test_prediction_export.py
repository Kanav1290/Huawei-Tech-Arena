import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.prediction_export import (
    build_prediction_records,
    compute_xz_oracle_summary,
    write_prediction_csv,
)


class PredictionExportTests(unittest.TestCase):
    def test_writes_one_row_per_landmark(self):
        pred = np.arange(85 * 3, dtype=float).reshape(85, 3)
        gt = pred + 0.5

        record = {
            "subject_id": "P0001",
            "side": "left",
            "pred": pred,
            "gt": gt,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "predictions.csv"
            write_prediction_csv([record], output_path)

            with output_path.open(newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(len(rows), 85)
        self.assertEqual(
            list(rows[0]),
            [
                "subject_id",
                "side",
                "landmark_index",
                "contour",
                "pred_x_mm",
                "pred_y_mm",
                "pred_z_mm",
                "gt_x_mm",
                "gt_y_mm",
                "gt_z_mm",
            ],
        )

        self.assertEqual(rows[0]["subject_id"], "P0001")
        self.assertEqual(rows[0]["side"], "left")
        self.assertEqual(rows[0]["contour"], "outer_helix")
        self.assertEqual(rows[25]["contour"], "concha")
        self.assertEqual(rows[55]["contour"], "inner_helix")
        self.assertEqual(rows[75]["contour"], "sup_antihelix")

        self.assertEqual(float(rows[25]["pred_x_mm"]), 75.0)
        self.assertEqual(float(rows[25]["gt_x_mm"]), 75.5)

    def test_builds_records_in_landmark_order(self):
        contour_sizes = {
            "outer_helix": 25,
            "concha": 30,
            "inner_helix": 20,
            "sup_antihelix": 10,
        }
        result = {
            "pred_raw": {
                name: np.full((size, 3), value, dtype=float)
                for value, (name, size) in enumerate(contour_sizes.items(), start=1)
            },
            "gt": {
                name: np.zeros((size, 3), dtype=float)
                for name, size in contour_sizes.items()
            },
        }

        records = build_prediction_records(
            [result], ["/tmp/processed/P0123_right.npz"]
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["subject_id"], "P0123")
        self.assertEqual(records[0]["side"], "right")
        self.assertEqual(records[0]["pred"].shape, (85, 3))
        np.testing.assert_array_equal(records[0]["pred"][24], [1, 1, 1])
        np.testing.assert_array_equal(records[0]["pred"][25], [2, 2, 2])
        np.testing.assert_array_equal(records[0]["pred"][55], [3, 3, 3])
        np.testing.assert_array_equal(records[0]["pred"][75], [4, 4, 4])

    def test_xz_oracle_keeps_only_pointnet_y_error(self):
        gt = np.zeros((85, 3), dtype=float)
        pred = np.tile([3.0, 4.0, 12.0], (85, 1))

        summary = compute_xz_oracle_summary([{
            "subject_id": "P0001",
            "side": "left",
            "pred": pred,
            "gt": gt,
        }])

        self.assertEqual(summary["n_ears"], 1)
        self.assertEqual(summary["n_landmarks"], 85)
        self.assertAlmostEqual(
            summary["overall"]["baseline_raw_3d"]["mean_mm"], 13.0
        )
        self.assertAlmostEqual(
            summary["overall"]["oracle_gt_x_pointnet_y_gt_z"]["mean_mm"],
            4.0,
        )
        self.assertAlmostEqual(
            summary["overall"]["mean_improvement_mm"], 9.0
        )
        self.assertAlmostEqual(
            summary["absolute_axis_error"]["x"]["mean_mm"], 3.0
        )
        self.assertAlmostEqual(
            summary["absolute_axis_error"]["y"]["mean_mm"], 4.0
        )
        self.assertAlmostEqual(
            summary["absolute_axis_error"]["z"]["mean_mm"], 12.0
        )


if __name__ == "__main__":
    unittest.main()
