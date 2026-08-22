import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline_2d import infer_dataset


class DatasetInferenceCliTests(unittest.TestCase):
    def test_parses_batch_inference_arguments(self):
        args = infer_dataset.parse_args([
            "--checkpoint",
            "checkpoints_2d/best_model.pt",
            "--mesh-dir",
            "Data/mesh",
            "--output",
            "predictions/unet_xz.csv",
        ])

        self.assertEqual(
            args.checkpoint,
            Path("checkpoints_2d/best_model.pt"),
        )
        self.assertEqual(
            args.mesh_dir,
            Path("Data/mesh"),
        )
        self.assertEqual(
            args.output,
            Path("predictions/unet_xz.csv"),
        )
        self.assertEqual(args.side, "both")
        self.assertEqual(args.device, "cpu")
        self.assertEqual(
            args.model_name,
            "residual_unet_2d",
        )

    def test_main_loads_checkpoint_once_and_writes_combined_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint_path = root / "best_model.pt"
            mesh_directory = root / "meshes"
            output_path = root / "unet_predictions.csv"
            temporary_output = output_path.with_name(
                output_path.name + ".tmp"
            )

            mesh_paths = [
                mesh_directory / "P0001.ply",
                mesh_directory / "P0002.ply",
            ]
            bundle = SimpleNamespace(
                device="cpu",
                checkpoint_path=checkpoint_path,
                epoch=38,
            )
            fake_rows = [
                {
                    "subject_id": "P0001",
                    "side": "left",
                    "landmark_index": 0,
                    "contour": "outer_helix",
                    "model_name": "residual_unet_2d",
                    "pred_u_px": 10.0,
                    "pred_v_px": 20.0,
                    "pred_x_mm": 1.0,
                    "pred_z_mm": 2.0,
                    "confidence": 0.8,
                },
                {
                    "subject_id": "P0001",
                    "side": "right",
                    "landmark_index": 0,
                    "contour": "outer_helix",
                    "model_name": "residual_unet_2d",
                    "pred_u_px": 11.0,
                    "pred_v_px": 21.0,
                    "pred_x_mm": 1.5,
                    "pred_z_mm": 2.5,
                    "confidence": 0.7,
                },
            ]

            def fake_write_prediction_rows(rows, path):
                Path(path).write_text(
                    "synthetic combined CSV\n",
                    encoding="utf-8",
                )

            with (
                patch.object(
                    infer_dataset,
                    "discover_mesh_paths",
                    return_value=mesh_paths,
                ) as discover_mock,
                patch.object(
                    infer_dataset,
                    "load_inference_bundle",
                    return_value=bundle,
                ) as load_mock,
                patch.object(
                    infer_dataset,
                    "predict_mesh_dataset_rows",
                    return_value=fake_rows,
                ) as predict_mock,
                patch.object(
                    infer_dataset,
                    "write_prediction_rows",
                    side_effect=fake_write_prediction_rows,
                ) as write_mock,
                patch("builtins.print"),
            ):
                exit_code = infer_dataset.main([
                    "--checkpoint",
                    str(checkpoint_path),
                    "--mesh-dir",
                    str(mesh_directory),
                    "--output",
                    str(output_path),
                ])

            self.assertEqual(exit_code, 0)

            discover_mock.assert_called_once_with(mesh_directory)
            load_mock.assert_called_once_with(
                checkpoint_path=checkpoint_path,
                device="cpu",
            )
            predict_mock.assert_called_once_with(
                bundle=bundle,
                mesh_paths=mesh_paths,
                side="both",
                model_name="residual_unet_2d",
            )
            write_mock.assert_called_once_with(
                fake_rows,
                temporary_output,
            )

            self.assertTrue(output_path.is_file())
            self.assertFalse(temporary_output.exists())
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "synthetic combined CSV\n",
            )

    def test_preserves_existing_output_when_csv_write_fails(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint_path = root / "best_model.pt"
            mesh_directory = root / "meshes"
            output_path = root / "unet_predictions.csv"
            temporary_output = output_path.with_name(
                output_path.name + ".tmp"
            )

            output_path.write_text(
                "previous predictions\n",
                encoding="utf-8",
            )

            mesh_paths = [
                mesh_directory / "P0001.ply",
            ]
            bundle = SimpleNamespace(
                device="cpu",
                checkpoint_path=checkpoint_path,
                epoch=38,
            )
            fake_rows = [
                {
                    "subject_id": "P0001",
                    "side": "left",
                    "landmark_index": 0,
                    "contour": "outer_helix",
                    "model_name": "residual_unet_2d",
                    "pred_u_px": 10.0,
                    "pred_v_px": 20.0,
                    "pred_x_mm": 1.0,
                    "pred_z_mm": 2.0,
                    "confidence": 0.8,
                },
            ]

            def failing_write_prediction_rows(rows, path):
                Path(path).write_text(
                    "partial new output\n",
                    encoding="utf-8",
                )
                raise OSError("simulated CSV write failure")

            with (
                patch.object(
                    infer_dataset,
                    "discover_mesh_paths",
                    return_value=mesh_paths,
                ),
                patch.object(
                    infer_dataset,
                    "load_inference_bundle",
                    return_value=bundle,
                ),
                patch.object(
                    infer_dataset,
                    "predict_mesh_dataset_rows",
                    return_value=fake_rows,
                ),
                patch.object(
                    infer_dataset,
                    "write_prediction_rows",
                    side_effect=failing_write_prediction_rows,
                ) as write_mock,
                patch("builtins.print"),
            ):
                with self.assertRaisesRegex(
                    OSError,
                    "simulated CSV write failure",
                ):
                    infer_dataset.main([
                        "--checkpoint",
                        str(checkpoint_path),
                        "--mesh-dir",
                        str(mesh_directory),
                        "--output",
                        str(output_path),
                    ])

            write_mock.assert_called_once_with(
                fake_rows,
                temporary_output,
            )
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "previous predictions\n",
            )
            self.assertFalse(temporary_output.exists())


if __name__ == "__main__":
    unittest.main()