import unittest

import numpy as np

from pipeline_2d.attach_ground_truth import attach_ground_truth_rows
from pipeline_2d.prediction_io import contour_for_index


def _prediction_rows(subject_ids):
    rows = {}
    for subject_id in subject_ids:
        for side in ("left", "right"):
            for index in range(85):
                key = (subject_id, side, index)
                rows[key] = {
                    "subject_id": subject_id,
                    "side": side,
                    "landmark_index": str(index),
                    "contour": contour_for_index(index),
                    "pred_x_mm": "1.0",
                    "pred_y_mm": "2.0",
                    "pred_z_mm": "3.0",
                }
    return rows


class AttachGroundTruthTests(unittest.TestCase):
    def test_filters_to_split_and_attaches_xyz_by_semantic_key(self):
        rows = _prediction_rows(["P0001", "P0002"])

        def load_labels(subject_id, side):
            side_offset = 100.0 if side == "right" else 0.0
            subject_offset = 1000.0 if subject_id == "P0002" else 0.0
            indices = np.arange(85, dtype=float)
            return np.column_stack([
                indices + subject_offset,
                indices + side_offset,
                -indices,
            ])

        labelled = attach_ground_truth_rows(
            rows,
            load_labels,
            subject_ids=["P0002"],
        )

        self.assertEqual(len(labelled), 170)
        self.assertEqual({row["subject_id"] for row in labelled}, {"P0002"})
        right_last = next(
            row for row in labelled
            if row["side"] == "right" and row["landmark_index"] == "84"
        )
        self.assertEqual(right_last["gt_x_mm"], 1084.0)
        self.assertEqual(right_last["gt_y_mm"], 184.0)
        self.assertEqual(right_last["gt_z_mm"], -84.0)

    def test_rejects_selected_subject_missing_from_predictions(self):
        rows = _prediction_rows(["P0001"])

        with self.assertRaisesRegex(ValueError, "missing from predictions"):
            attach_ground_truth_rows(
                rows,
                lambda subject_id, side: np.zeros((85, 3)),
                subject_ids=["P0002"],
            )


if __name__ == "__main__":
    unittest.main()
