import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch import nn

from Example_notebook_data.src.projection_dataset import (
    ProjectionDatasetContract,
)
from pipeline_2d.infer_mesh import predict_mesh_rows
from pipeline_2d.inference import InferenceBundle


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


class MeshInferenceTests(unittest.TestCase):
    def test_predicts_both_ears_from_one_mesh_file(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        vertices = np.array([
            [5.0, 1.2, 12.0],
            [15.0, 1.5, 25.0],
            [25.0, 1.8, 38.0],
            [5.0, -1.2, 12.0],
            [15.0, -1.5, 25.0],
            [25.0, -1.8, 38.0],
        ])
        faces = np.array([
            [0, 1, 2],
            [3, 4, 5],
        ])
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False,
        )
        bundle = InferenceBundle(
            model=FixedPeakModel(contract.landmark_count),
            contract=contract,
            device=torch.device("cpu"),
            checkpoint_path=Path("synthetic_checkpoint.pt"),
            epoch=None,
            best_val_xz_mm=None,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            mesh_path = Path(temporary_directory) / "P0001.ply"
            mesh.export(mesh_path)

            rows = predict_mesh_rows(
                bundle=bundle,
                mesh_path=mesh_path,
                subject_id="P0001",
                side="both",
            )

        self.assertEqual(len(rows), 170)
        self.assertEqual(
            [row["side"] for row in rows[:85]],
            ["left"] * 85,
        )
        self.assertEqual(
            [row["side"] for row in rows[85:]],
            ["right"] * 85,
        )
        self.assertAlmostEqual(rows[0]["pred_x_mm"], 15.0)
        self.assertAlmostEqual(rows[0]["pred_z_mm"], 25.0)
        self.assertAlmostEqual(rows[85]["pred_x_mm"], 15.0)
        self.assertAlmostEqual(rows[85]["pred_z_mm"], 25.0)


if __name__ == "__main__":
    unittest.main()