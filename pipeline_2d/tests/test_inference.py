import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from Example_notebook_data.src.projection_dataset import (
    ProjectionDatasetContract,
)
from pipeline_2d.inference import (
    InferenceBundle,
    load_inference_bundle,
    predict_ear_rows,
    predict_projection_image,
)
from pipeline_2d.model import PinnaHeatmapNet


class FixedPeakModel(nn.Module):
    def __init__(self, landmark_count: int) -> None:
        super().__init__()
        self.landmark_count = landmark_count

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, height, width = image.shape
        logits = torch.full(
            (batch, self.landmark_count, height, width),
            -10.0,
            device=image.device,
        )
        logits[:, :, 1, 2] = 10.0
        return {"main": logits}


class InferenceTests(unittest.TestCase):
    def test_predicts_pixels_without_ground_truth(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        image = np.zeros((2, 3, 5), dtype=np.float32)
        image[1] = 1.0
        model = FixedPeakModel(contract.landmark_count)

        pixels, confidence = predict_projection_image(
            model=model,
            image=image,
            contract=contract,
            device="cpu",
        )

        self.assertEqual(pixels.shape, (85, 2))
        self.assertEqual(confidence.shape, (85,))
        np.testing.assert_allclose(
            pixels,
            np.tile([2.0, 1.0], (85, 1)),
        )
        expected_confidence = torch.sigmoid(torch.tensor(10.0)).item()
        np.testing.assert_allclose(
            confidence,
            expected_confidence,
            rtol=1e-6,
        )
        self.assertFalse(model.training)

    def test_loads_model_and_contract_from_checkpoint(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(32, 32),
        )
        original_model = PinnaHeatmapNet(
            in_channels=2,
            n_landmarks=contract.landmark_count,
            width=8,
        )

        checkpoint = {
            "model_state": original_model.state_dict(),
            "model_config": original_model.config(),
            "contract": contract.to_dict(),
            "epoch": 7,
            "best_val_xz_mm": 1.25,
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory) / "best_model.pt"
            )
            torch.save(checkpoint, checkpoint_path)

            bundle = load_inference_bundle(
                checkpoint_path,
                device="cpu",
            )

        self.assertEqual(bundle.device, torch.device("cpu"))
        self.assertEqual(bundle.contract, contract)
        self.assertEqual(bundle.epoch, 7)
        self.assertAlmostEqual(bundle.best_val_xz_mm, 1.25)
        self.assertEqual(
            bundle.model.config(),
            original_model.config(),
        )
        self.assertFalse(bundle.model.training)

        parameter_name = next(iter(original_model.state_dict()))
        torch.testing.assert_close(
            bundle.model.state_dict()[parameter_name],
            original_model.state_dict()[parameter_name],
        )

    def test_predicts_one_ear_from_vertices_without_landmarks(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        vertices = np.array([
            [5.0, 1.2, 12.0],
            [15.0, 1.5, 25.0],
            [25.0, 1.8, 38.0],
        ])

        bundle = InferenceBundle(
            model=FixedPeakModel(contract.landmark_count),
            contract=contract,
            device=torch.device("cpu"),
            checkpoint_path=Path("synthetic_checkpoint.pt"),
            epoch=None,
            best_val_xz_mm=None,
        )

        rows = predict_ear_rows(
            bundle=bundle,
            vertices=vertices,
            subject_id="P0001",
            side="left",
        )

        self.assertEqual(len(rows), contract.landmark_count)
        self.assertEqual(rows[0]["subject_id"], "P0001")
        self.assertEqual(rows[0]["side"], "left")
        self.assertEqual(rows[0]["model_name"], "residual_unet_2d")
        self.assertEqual(rows[0]["landmark_index"], 0)
        self.assertAlmostEqual(rows[0]["pred_u_px"], 2.0)
        self.assertAlmostEqual(rows[0]["pred_v_px"], 1.0)
        self.assertAlmostEqual(rows[0]["pred_x_mm"], 15.0)
        self.assertAlmostEqual(rows[0]["pred_z_mm"], 25.0)

        contains_ground_truth = any(
            field.startswith("gt_")
            for row in rows
            for field in row
        )
        self.assertFalse(contains_ground_truth)


if __name__ == "__main__":
    unittest.main()