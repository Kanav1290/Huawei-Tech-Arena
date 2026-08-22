import unittest

from pipeline_2d.ensemble_three import (
    apply_three_model_ensemble,
    tune_three_model_fusion,
    validate_three_model_weights,
)
from pipeline_2d.prediction_io import contour_for_index


def _labelled_prediction_rows():
    pointnet = {}
    ptv3 = {}
    unet = {}
    for index in range(85):
        key = ("P0001", "left", index)
        common = {
            "subject_id": "P0001",
            "side": "left",
            "landmark_index": str(index),
            "contour": contour_for_index(index),
            "gt_x_mm": 0.0,
            "gt_y_mm": 0.0,
            "gt_z_mm": 0.0,
            "confidence": 0.8,
        }
        pointnet[key] = {
            **common,
            "model_name": "pointnet2",
            "pred_x_mm": 2.0,
            "pred_y_mm": 0.0,
            "pred_z_mm": 3.0,
        }
        ptv3[key] = {
            **common,
            "model_name": "ptv3_finetune",
            "pred_x_mm": 0.0,
            "pred_y_mm": 4.0,
            "pred_z_mm": 2.0,
        }
        unet[key] = {
            **common,
            "model_name": "residual_unet_2d",
            "pred_x_mm": 5.0,
            "pred_z_mm": 0.0,
        }
    return pointnet, ptv3, unet


class ThreeModelEnsembleTests(unittest.TestCase):
    def test_tunes_each_axis_and_applies_without_ground_truth(self):
        pointnet, ptv3, unet = _labelled_prediction_rows()

        weights = tune_three_model_fusion(
            pointnet,
            ptv3,
            unet,
            step=0.5,
        )

        self.assertEqual(weights["recommended_mode"], "global")
        self.assertEqual(
            weights["global"]["x"],
            {"pointnet": 0.0, "ptv3": 1.0, "unet": 0.0},
        )
        self.assertEqual(
            weights["global"]["y"],
            {"pointnet": 1.0, "ptv3": 0.0},
        )
        self.assertEqual(
            weights["global"]["z"],
            {"pointnet": 0.0, "ptv3": 0.0, "unet": 1.0},
        )
        self.assertEqual(weights["global"]["mean_3d_error_mm"], 0.0)

        rows, summary = apply_three_model_ensemble(
            pointnet,
            ptv3,
            unet,
            weights,
        )

        self.assertEqual(len(rows), 85)
        self.assertEqual(rows[0]["pred_x_mm"], 0.0)
        self.assertEqual(rows[0]["pred_y_mm"], 0.0)
        self.assertEqual(rows[0]["pred_z_mm"], 0.0)
        self.assertFalse(any(field.startswith("gt_") for field in rows[0]))
        self.assertFalse(summary["ground_truth_used"])

    def test_rejects_weights_that_do_not_sum_to_one(self):
        weights = {
            "mode": "global",
            "global": {
                "x": {"pointnet": 0.5, "ptv3": 0.5, "unet": 0.5},
                "y": {"pointnet": 0.5, "ptv3": 0.5},
                "z": {"pointnet": 0.5, "ptv3": 0.25, "unet": 0.25},
            },
        }

        with self.assertRaisesRegex(ValueError, "weights must sum to 1"):
            validate_three_model_weights(weights)

    def test_rejects_mismatched_model_keys(self):
        pointnet, ptv3, unet = _labelled_prediction_rows()
        del ptv3[("P0001", "left", 84)]

        with self.assertRaisesRegex(ValueError, "prediction keys differ"):
            tune_three_model_fusion(pointnet, ptv3, unet, step=0.5)


if __name__ == "__main__":
    unittest.main()
