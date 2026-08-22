import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ptv3_finetune_pipeline import infer_dataset
from ptv3_finetune_pipeline.preprocessing import Ptv3PreprocessConfig


class Ptv3DatasetInferenceCliTests(unittest.TestCase):
    def test_loads_checkpoint_once_and_atomically_writes_predictions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint_path = root / "best_model.pt"
            mesh_directory = root / "mesh"
            output_path = root / "ptv3_predictions.csv"
            mesh_paths = [
                mesh_directory / "P0001.ply",
                mesh_directory / "P0002.ply",
            ]
            bundle = SimpleNamespace(
                device="cuda",
                checkpoint_path=checkpoint_path,
                epoch=12,
                val_med_mm=1.1,
                n_sample=8192,
            )
            fake_rows = [
                {
                    "subject_id": "P0001",
                    "side": "left",
                    "landmark_index": 0,
                    "contour": "outer_helix",
                    "model_name": "ptv3_finetune",
                    "pred_x_mm": 1.0,
                    "pred_y_mm": 2.0,
                    "pred_z_mm": 3.0,
                    "confidence": 0.8,
                }
            ]

            def fake_write(rows, path):
                Path(path).write_text("synthetic PTv3 CSV\n", encoding="utf-8")

            with (
                patch.object(
                    infer_dataset,
                    "discover_mesh_paths",
                    return_value=mesh_paths,
                ),
                patch.object(
                    infer_dataset,
                    "load_ptv3_inference_bundle",
                    return_value=bundle,
                ) as load_mock,
                patch.object(
                    infer_dataset,
                    "predict_ptv3_dataset_rows",
                    return_value=fake_rows,
                ) as predict_mock,
                patch.object(
                    infer_dataset,
                    "write_ptv3_prediction_rows",
                    side_effect=fake_write,
                ) as write_mock,
                patch("builtins.print"),
            ):
                result = infer_dataset.main([
                    "--checkpoint",
                    str(checkpoint_path),
                    "--mesh-dir",
                    str(mesh_directory),
                    "--output",
                    str(output_path),
                    "--device",
                    "cuda",
                ])

            self.assertEqual(result, 0)
            load_mock.assert_called_once_with(
                checkpoint_path=checkpoint_path,
                device="cuda",
            )
            predict_mock.assert_called_once_with(
                bundle=bundle,
                mesh_paths=mesh_paths,
                side="both",
                model_name="ptv3_finetune",
                preprocess_config=Ptv3PreprocessConfig(),
            )
            write_mock.assert_called_once_with(
                fake_rows,
                output_path.with_name(output_path.name + ".tmp"),
            )
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "synthetic PTv3 CSV\n",
            )
            self.assertFalse(
                output_path.with_name(output_path.name + ".tmp").exists()
            )


if __name__ == "__main__":
    unittest.main()
