import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ptv3_finetune_pipeline.inference import (
    CONTOUR_SIZES,
    Ptv3InferenceBundle,
    predict_prepared_ear,
)
from ptv3_finetune_pipeline.prediction_io import (
    build_ptv3_prediction_rows,
)
from ptv3_finetune_pipeline.preprocessing import PreparedEar


class FixedPtv3Output(nn.Module):
    def forward(self, points):
        predictions = {}
        heatmaps = {}
        for contour, count in CONTOUR_SIZES.items():
            predictions[contour] = torch.zeros(
                (1, count, 3),
                device=points.device,
            )
            logits = torch.zeros(
                (1, count, points.shape[1]),
                device=points.device,
            )
            logits[:, :, -1] = 1.0
            heatmaps[contour] = logits
        return predictions, heatmaps


class Ptv3InferenceTests(unittest.TestCase):
    def test_predicts_85_physical_landmarks_without_ground_truth(self):
        prepared = PreparedEar(
            points=np.zeros((3, 7), dtype=np.float32),
            centroid=np.array([1.0, 61.0, 2.0], dtype=np.float32),
            scale=10.0,
            side="right",
            cropped_vertex_count=3,
            used_fallback_crop=False,
        )
        bundle = Ptv3InferenceBundle(
            model=FixedPtv3Output(),
            device=torch.device("cpu"),
            checkpoint_path=Path("synthetic.pt"),
            epoch=1,
            val_med_mm=1.0,
            n_sample=3,
            heatmap_temperature=10.0,
        )

        prediction, confidence = predict_prepared_ear(bundle, prepared)
        rows = build_ptv3_prediction_rows(
            subject_id="P0001",
            side="right",
            predicted_xyz_mm=prediction,
            confidence=confidence,
        )

        self.assertEqual(prediction.shape, (85, 3))
        self.assertEqual(confidence.shape, (85,))
        np.testing.assert_allclose(prediction[:, 0], 1.0)
        np.testing.assert_allclose(prediction[:, 1], -61.0)
        np.testing.assert_allclose(prediction[:, 2], 2.0)
        self.assertEqual(len(rows), 85)
        self.assertEqual(rows[0]["contour"], "outer_helix")
        self.assertEqual(rows[84]["contour"], "sup_antihelix")
        self.assertFalse(
            any(field.startswith("gt_") for field in rows[0])
        )


if __name__ == "__main__":
    unittest.main()
