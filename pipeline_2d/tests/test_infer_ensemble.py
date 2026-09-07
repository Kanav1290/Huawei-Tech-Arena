import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pipeline_2d import infer_ensemble


class EnsembleInferenceCliTests(unittest.TestCase):
    def test_runs_all_models_then_fusion_and_validates_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = self._make_config(root)
            calls = []

            def fake_runner(stage, source_root, environment):
                calls.append(stage)
                self.assertEqual(source_root, config.source_root)
                self.assertEqual(
                    environment["PYTHONPATH"].split(os.pathsep)[0],
                    str(config.source_root),
                )
                stage.output.parent.mkdir(parents=True, exist_ok=True)
                if stage.name == "fusion":
                    self._write_valid_output(stage.output)
                else:
                    stage.output.write_text("predictions\n", encoding="utf-8")

            summary = infer_ensemble.run_ensemble_inference(
                config,
                runner=fake_runner,
            )

            self.assertEqual(
                [stage.name for stage in calls],
                ["pointnet2", "ptv3", "unet", "fusion"],
            )
            self.assertEqual(calls[0].command[0], str(config.pointnet_python))
            self.assertEqual(calls[1].command[0], str(config.ptv3_python))
            self.assertEqual(calls[2].command[0], str(config.unet_python))
            self.assertEqual(calls[3].command[0], str(config.fusion_python))
            self.assertEqual(summary["output_validation"]["n_rows"], 170)
            self.assertEqual(summary["output_validation"]["n_ears"], 2)
            self.assertFalse(
                summary["output_validation"]["ground_truth_fields_present"]
            )
            self.assertTrue(config.output.is_file())
            self.assertTrue(config.summary.is_file())
            self.assertFalse(
                infer_ensemble._fusion_candidate_path(config.output).exists()
            )
            saved = json.loads(config.summary.read_text(encoding="utf-8"))
            self.assertEqual(saved["pipeline"], "pointnet2_ptv3_unet")
            self.assertFalse(saved["ground_truth_used"])

    def test_stops_immediately_when_a_model_stage_fails(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = self._make_config(root)
            calls = []
            config.output.parent.mkdir(parents=True)
            config.output.write_text("previous output\n", encoding="utf-8")

            def failing_runner(stage, source_root, environment):
                calls.append(stage.name)
                if stage.name == "ptv3":
                    raise subprocess.CalledProcessError(7, stage.command)
                stage.output.parent.mkdir(parents=True, exist_ok=True)
                stage.output.write_text("predictions\n", encoding="utf-8")

            with self.assertRaises(subprocess.CalledProcessError):
                infer_ensemble.run_ensemble_inference(
                    config,
                    runner=failing_runner,
                )

            self.assertEqual(calls, ["pointnet2", "ptv3"])
            self.assertEqual(
                config.output.read_text(encoding="utf-8"),
                "previous output\n",
            )
            self.assertFalse(config.summary.exists())

    def test_dry_run_validates_and_prints_plan_without_execution(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = self._make_config(root)

            def unexpected_runner(stage, source_root, environment):
                self.fail("dry-run must not execute a stage")

            plan = infer_ensemble.run_ensemble_inference(
                config,
                runner=unexpected_runner,
                dry_run=True,
            )

            self.assertTrue(plan["dry_run"])
            self.assertEqual(
                [stage["name"] for stage in plan["stages"]],
                ["pointnet2", "ptv3", "unet", "fusion"],
            )
            self.assertFalse(config.work_dir.exists())
            self.assertFalse(config.output.exists())
            self.assertFalse(config.summary.exists())

    def test_rejects_ground_truth_fields_in_final_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "ensemble.csv"
            mesh = root / "P0001.ply"
            mesh.touch()
            with output.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=(
                        "subject_id",
                        "side",
                        "landmark_index",
                        "model_name",
                        "pred_x_mm",
                        "pred_y_mm",
                        "pred_z_mm",
                        "gt_x_mm",
                    ),
                )
                writer.writeheader()

            with self.assertRaisesRegex(
                ValueError,
                "must not contain ground-truth fields",
            ):
                infer_ensemble.validate_ensemble_output(
                    output,
                    mesh_paths=[mesh],
                    side="both",
                )

    def test_rejects_invalid_weights_before_running_models(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = self._make_config(root)
            config.weights.write_text(
                json.dumps({
                    "mode": "global",
                    "global": {
                        "x": {
                            "pointnet": 0.5,
                            "ptv3": 0.5,
                            "unet": 0.5,
                        },
                        "y": {"pointnet": 0.5, "ptv3": 0.5},
                        "z": {
                            "pointnet": 0.3,
                            "ptv3": 0.35,
                            "unet": 0.35,
                        },
                    },
                }),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "weights must sum to 1"):
                infer_ensemble.run_ensemble_inference(config)

            self.assertFalse(config.work_dir.exists())

    def test_preserves_virtual_environment_python_symlink(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = root / "base-python"
            target.touch()
            environment_dir = root / "environment" / "bin"
            environment_dir.mkdir(parents=True)
            environment_python = environment_dir / "python"
            environment_python.symlink_to(target)

            resolved = infer_ensemble._resolve_python(environment_python)

            self.assertEqual(resolved, environment_python.absolute())
            self.assertNotEqual(resolved, target)

    def _make_config(self, root):
        mesh_dir = root / "meshes"
        mesh_dir.mkdir()
        (mesh_dir / "P0001.ply").touch()
        source_root = Path(infer_ensemble.__file__).resolve().parents[1]
        executables = []
        for name in ("pointnet-python", "ptv3-python", "unet-python"):
            executable = root / name
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
            executables.append(executable)
        inputs = []
        for name in ("pointnet.pt", "ptv3.pt", "unet.pt"):
            input_path = root / name
            input_path.touch()
            inputs.append(input_path)
        weights_path = root / "weights.json"
        weights_path.write_text(
            json.dumps({
                "mode": "global",
                "global": {
                    "x": {"pointnet": 0.25, "ptv3": 0.35, "unet": 0.4},
                    "y": {"pointnet": 0.5, "ptv3": 0.5},
                    "z": {"pointnet": 0.3, "ptv3": 0.35, "unet": 0.35},
                },
            }),
            encoding="utf-8",
        )
        return infer_ensemble.EnsembleInferenceConfig(
            mesh_dir=mesh_dir,
            pointnet_checkpoint=inputs[0],
            ptv3_checkpoint=inputs[1],
            unet_checkpoint=inputs[2],
            weights=weights_path,
            output=root / "results" / "ensemble.csv",
            work_dir=root / "work",
            summary=root / "results" / "ensemble_summary.json",
            source_root=source_root,
            pointnet_python=executables[0],
            ptv3_python=executables[1],
            unet_python=executables[2],
            fusion_python=executables[2],
        )

    def _write_valid_output(self, output_path):
        fieldnames = (
            "subject_id",
            "side",
            "landmark_index",
            "model_name",
            "pred_x_mm",
            "pred_y_mm",
            "pred_z_mm",
        )
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            for side in ("left", "right"):
                for landmark_index in range(85):
                    writer.writerow({
                        "subject_id": "P0001",
                        "side": side,
                        "landmark_index": landmark_index,
                        "model_name": "pointnet2_ptv3_unet_ensemble",
                        "pred_x_mm": 1.0,
                        "pred_y_mm": 2.0,
                        "pred_z_mm": 3.0,
                    })


if __name__ == "__main__":
    unittest.main()
