import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.inference import (
    CONTOUR_SIZES,
    PointnetInferenceBundle,
    predict_prepared_ear,
)
from ptv3_finetune_pipeline.preprocessing import PreparedEar


class FakePointnetModel(torch.nn.Module):
    def forward(self, points):
        predictions = {}
        heatmaps = {}
        for contour, count in CONTOUR_SIZES.items():
            predictions[contour] = torch.zeros(
                (1, count, 3),
                dtype=points.dtype,
                device=points.device,
            )
            heatmaps[contour] = torch.zeros(
                (1, count, points.shape[1]),
                dtype=points.dtype,
                device=points.device,
            )
        return predictions, heatmaps


class PointnetInferenceTests(unittest.TestCase):
    def test_predicts_85_landmarks_and_restores_right_y(self):
        bundle = PointnetInferenceBundle(
            model=FakePointnetModel(),
            device=torch.device("cpu"),
            checkpoint_path=Path("best_model.pt"),
            epoch=195,
            val_med_mm=1.329,
            n_sample=4,
            heatmap_temperature=10.0,
        )
        prepared = PreparedEar(
            points=np.zeros((4, 7), dtype=np.float32),
            centroid=np.array([1.0, 60.0, 3.0], dtype=np.float32),
            scale=2.0,
            side="right",
            cropped_vertex_count=100,
            used_fallback_crop=False,
        )

        prediction, confidence = predict_prepared_ear(bundle, prepared)

        self.assertEqual(prediction.shape, (85, 3))
        self.assertEqual(confidence.shape, (85,))
        np.testing.assert_allclose(
            prediction,
            np.tile([1.0, -60.0, 3.0], (85, 1)),
        )
        np.testing.assert_allclose(confidence, np.full(85, 0.25))


if __name__ == "__main__":
    unittest.main()
