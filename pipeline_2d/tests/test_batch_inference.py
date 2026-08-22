import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, sentinel

from pipeline_2d import infer_mesh


class BatchInferenceTests(unittest.TestCase):
    def test_predicts_meshes_in_subject_id_order(self):
        mesh_p0002 = Path("P0002.ply")
        mesh_p0001 = Path("P0001.ply")

        def fake_predict_mesh_rows(
            *,
            bundle,
            mesh_path,
            subject_id,
            side,
            model_name,
        ):
            requested_sides = (
                ("left", "right")
                if side == "both"
                else (side,)
            )

            return [
                {
                    "subject_id": subject_id,
                    "side": ear_side,
                    "landmark_index": landmark_index,
                    "model_name": model_name,
                }
                for ear_side in requested_sides
                for landmark_index in range(85)
            ]

        with patch.object(
            infer_mesh,
            "predict_mesh_rows",
            side_effect=fake_predict_mesh_rows,
        ) as predict_mock:
            rows = infer_mesh.predict_mesh_dataset_rows(
                bundle=sentinel.bundle,
                mesh_paths=[mesh_p0002, mesh_p0001],
                side="both",
                model_name="test_unet",
            )

        expected_keys = [
            (subject_id, side, landmark_index)
            for subject_id in ("P0001", "P0002")
            for side in ("left", "right")
            for landmark_index in range(85)
        ]
        actual_keys = [
            (
                row["subject_id"],
                row["side"],
                row["landmark_index"],
            )
            for row in rows
        ]

        self.assertEqual(len(rows), 340)
        self.assertEqual(actual_keys, expected_keys)
        self.assertTrue(
            all(row["model_name"] == "test_unet" for row in rows)
        )

        self.assertEqual(predict_mock.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["mesh_path"]
                for call in predict_mock.call_args_list
            ],
            [mesh_p0001, mesh_p0002],
        )
        self.assertEqual(
            [
                call.kwargs["subject_id"]
                for call in predict_mock.call_args_list
            ],
            ["P0001", "P0002"],
        )
        self.assertTrue(
            all(
                call.kwargs["bundle"] is sentinel.bundle
                for call in predict_mock.call_args_list
            )
        )
        self.assertTrue(
            all(
                call.kwargs["side"] == "both"
                for call in predict_mock.call_args_list
            )
        )

    def test_discovers_top_level_meshes_in_subject_id_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            mesh_directory = Path(temporary_directory)

            mesh_p0002 = mesh_directory / "P0002.ply"
            mesh_p0001 = mesh_directory / "P0001.ply"
            unrelated_file = mesh_directory / "notes.txt"

            mesh_p0002.touch()
            mesh_p0001.touch()
            unrelated_file.touch()

            nested_directory = mesh_directory / "nested"
            nested_directory.mkdir()
            nested_mesh = nested_directory / "P0000.ply"
            nested_mesh.touch()

            discovered_paths = infer_mesh.discover_mesh_paths(
                mesh_directory
            )

            self.assertEqual(
                discovered_paths,
                [mesh_p0001, mesh_p0002],
            )

    def test_rejects_missing_mesh_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_directory = (
                Path(temporary_directory) / "missing_mesh_directory"
            )
            expected_message = (
                f"mesh directory does not exist: {missing_directory}"
            )

            with self.assertRaises(FileNotFoundError) as raised:
                infer_mesh.discover_mesh_paths(missing_directory)

            self.assertEqual(
                str(raised.exception),
                expected_message,
            )

    def test_rejects_directory_without_ply_meshes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            mesh_directory = Path(temporary_directory)

            unrelated_file = mesh_directory / "notes.txt"
            unrelated_file.touch()

            expected_message = (
                "no .ply mesh files found in directory: "
                f"{mesh_directory}"
            )

            with self.assertRaises(FileNotFoundError) as raised:
                infer_mesh.discover_mesh_paths(mesh_directory)

            self.assertEqual(
                str(raised.exception),
                expected_message,
            )


if __name__ == "__main__":
    unittest.main()