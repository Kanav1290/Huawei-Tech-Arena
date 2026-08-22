import unittest

import numpy as np

from pipeline_2d.fusion import apply_fusion, tune_fusion


def make_rows(base_xz, model_xz, y_error):
    base_rows = {}
    xz_rows = {}
    for index in range(85):
        key = ("P0001", "left", index)
        base_rows[key] = {
            "subject_id": key[0],
            "side": key[1],
            "landmark_index": str(key[2]),
            "contour": "",
            "pred_x_mm": str(base_xz[0]),
            "pred_y_mm": str(y_error),
            "pred_z_mm": str(base_xz[1]),
            "gt_x_mm": "0.0",
            "gt_y_mm": "0.0",
            "gt_z_mm": "0.0",
        }
        xz_rows[key] = {
            "subject_id": key[0],
            "side": key[1],
            "landmark_index": str(key[2]),
            "contour": "",
            "pred_x_mm": str(model_xz[0]),
            "pred_z_mm": str(model_xz[1]),
            "gt_x_mm": "0.0",
            "gt_z_mm": "0.0",
        }
    return base_rows, dict(reversed(list(xz_rows.items())))


class FusionTests(unittest.TestCase):
    def test_selects_accurate_xz_model_and_preserves_base_y(self):
        base, xz = make_rows(base_xz=(2.0, -3.0), model_xz=(0.0, 0.0), y_error=0.5)

        weights = tune_fusion(base, xz, step=0.5)
        rows, summary = apply_fusion(base, xz, weights)

        self.assertEqual(weights["global"]["alpha_x"], 1.0)
        self.assertEqual(weights["global"]["alpha_z"], 1.0)
        self.assertEqual(len(rows), 85)
        self.assertAlmostEqual(summary["mean_3d_error_mm"], 0.5)
        self.assertTrue(all(row["pred_y_mm"] == 0.5 for row in rows))

    def test_rejects_worse_xz_model_on_validation(self):
        base, xz = make_rows(base_xz=(0.0, 0.0), model_xz=(4.0, 6.0), y_error=0.25)

        weights = tune_fusion(base, xz, step=0.5)
        _, summary = apply_fusion(base, xz, weights)

        self.assertEqual(weights["global"]["alpha_x"], 0.0)
        self.assertEqual(weights["global"]["alpha_z"], 0.0)
        self.assertAlmostEqual(summary["mean_3d_error_mm"], 0.25)

    def test_rejects_mismatched_landmark_keys(self):
        base, xz = make_rows(base_xz=(0.0, 0.0), model_xz=(0.0, 0.0), y_error=0.0)
        xz.pop(next(iter(xz)))

        with self.assertRaisesRegex(ValueError, "prediction keys differ"):
            tune_fusion(base, xz)


if __name__ == "__main__":
    unittest.main()
