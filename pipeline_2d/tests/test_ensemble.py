import unittest

from pipeline_2d.ensemble import (
    apply_label_free_ensemble,
    validate_fusion_weights,
)


def _weights():
    return {
        "recommended_mode": "per_contour",
        "global": {"alpha_x": 0.5, "alpha_z": 0.5},
        "per_contour": {
            "outer_helix": {"alpha_x": 0.25, "alpha_z": 0.5},
            "concha": {"alpha_x": 1.0, "alpha_z": 0.0},
            "inner_helix": {"alpha_x": 0.6, "alpha_z": 0.4},
            "sup_antihelix": {"alpha_x": 0.3, "alpha_z": 0.7},
        },
    }


class LabelFreeEnsembleTests(unittest.TestCase):
    def test_applies_contour_weights_and_preserves_base_y(self):
        base = {}
        xz = {}
        for index in range(85):
            key = ("P0001", "left", index)
            contour = (
                "outer_helix" if index < 25
                else "concha" if index < 55
                else "inner_helix" if index < 75
                else "sup_antihelix"
            )
            base[key] = {
                "contour": contour,
                "model_name": "ptv3_finetune",
                "pred_x_mm": "0.0",
                "pred_y_mm": "5.0",
                "pred_z_mm": "10.0",
                "confidence": "0.8",
            }
            xz[key] = {
                "contour": contour,
                "model_name": "residual_unet_2d",
                "pred_x_mm": "4.0",
                "pred_z_mm": "6.0",
                "confidence": "0.6",
            }

        concha_key = ("P0001", "left", 25)
        base[concha_key].update({
            "pred_x_mm": "2.0",
            "pred_y_mm": "7.0",
            "pred_z_mm": "12.0",
            "confidence": "0.7",
        })
        xz[concha_key].update({
            "pred_x_mm": "8.0",
            "pred_z_mm": "20.0",
            "confidence": "0.9",
        })

        rows, summary = apply_label_free_ensemble(base, xz, _weights())

        self.assertEqual(len(rows), 85)
        self.assertAlmostEqual(rows[0]["pred_x_mm"], 1.0)
        self.assertAlmostEqual(rows[0]["pred_y_mm"], 5.0)
        self.assertAlmostEqual(rows[0]["pred_z_mm"], 8.0)
        self.assertAlmostEqual(rows[25]["pred_x_mm"], 8.0)
        self.assertAlmostEqual(rows[25]["pred_y_mm"], 7.0)
        self.assertAlmostEqual(rows[25]["pred_z_mm"], 12.0)
        self.assertFalse(any(field.startswith("gt_") for field in rows[0]))
        self.assertFalse(summary["ground_truth_used"])
        self.assertEqual(summary["mode"], "per_contour")

    def test_rejects_mismatched_semantic_keys(self):
        base = {
            ("P0001", "left", 0): {
                "pred_x_mm": 0,
                "pred_y_mm": 0,
                "pred_z_mm": 0,
            }
        }
        xz = {
            ("P0002", "left", 0): {
                "pred_x_mm": 0,
                "pred_z_mm": 0,
            }
        }

        with self.assertRaisesRegex(ValueError, "prediction keys differ"):
            apply_label_free_ensemble(base, xz, _weights())

    def test_rejects_an_incomplete_ear(self):
        base = {}
        xz = {}
        for index in range(84):
            key = ("P0001", "left", index)
            base[key] = {
                "pred_x_mm": 0,
                "pred_y_mm": 0,
                "pred_z_mm": 0,
            }
            xz[key] = {"pred_x_mm": 0, "pred_z_mm": 0}

        with self.assertRaisesRegex(ValueError, "indices 0..84 exactly"):
            apply_label_free_ensemble(base, xz, _weights())

    def test_rejects_out_of_range_alpha(self):
        weights = _weights()
        weights["per_contour"]["concha"]["alpha_x"] = 1.1

        with self.assertRaisesRegex(ValueError, "must be finite and in"):
            validate_fusion_weights(weights)


if __name__ == "__main__":
    unittest.main()
