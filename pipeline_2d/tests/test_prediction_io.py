import csv
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Example_notebook_data.src.projection_dataset import ProjectionDatasetContract
from pipeline_2d.prediction_io import pixels_to_xz_mm
import pipeline_2d.prediction_io as prediction_io


class PredictionIoTests(unittest.TestCase):
    def test_pixels_convert_to_physical_xz_coordinates(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        pixels = np.array([
            [0.0, 0.0],
            [4.0, 2.0],
            [2.0, 1.0],
        ])

        coordinates = pixels_to_xz_mm(pixels, contract)

        np.testing.assert_allclose(
            coordinates,
            [[0.0, 40.0], [30.0, 10.0], [15.0, 25.0]],
        )

    def test_rejects_coordinates_without_u_and_v(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 0.0, 0.0),
            canonical_bbox_max=(1.0, 1.0, 1.0),
        )

        with self.assertRaisesRegex(ValueError, "end in two coordinates"):
            pixels_to_xz_mm(np.zeros((85, 3)), contract)

    def test_builds_prediction_only_rows_for_one_ear(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )

        predicted_pixels = np.tile(
            np.array([2.0, 1.0]),
            (contract.landmark_count, 1),
        )
        confidence = np.linspace(
            0.1,
            0.9,
            contract.landmark_count,
        )

        rows = prediction_io.build_prediction_rows(
            subject_id="P0001",
            side="left",
            model_name="residual_unet_2d",
            predicted_pixels=predicted_pixels,
            confidence=confidence,
            contract=contract,
        )

        expected_fields = {
            "subject_id",
            "side",
            "landmark_index",
            "contour",
            "model_name",
            "pred_u_px",
            "pred_v_px",
            "pred_x_mm",
            "pred_z_mm",
            "confidence",
        }

        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), contract.landmark_count)
        self.assertEqual(set(rows[0]), expected_fields)
        actual_indices = [row["landmark_index"] for row in rows]
        expected_indices = list(range(contract.landmark_count))
        self.assertEqual(actual_indices, expected_indices)
        self.assertAlmostEqual(rows[0]["pred_x_mm"], 15.0)
        self.assertAlmostEqual(rows[0]["pred_z_mm"], 25.0)
        contains_gt = any(
            key.startswith("gt_")
            for row in rows
            for key in row
        )
        self.assertFalse(contains_gt)
        numeric_fields = (
            "pred_u_px",
            "pred_v_px",
            "pred_x_mm",
            "pred_z_mm",
            "confidence",
        )
        for field in numeric_fields:
            self.assertIs(type(rows[0][field]), float)

    def test_writes_prediction_only_rows_to_csv(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        predicted_pixels = np.tile(
            np.array([2.0, 1.0]),
            (contract.landmark_count, 1),
        )
        confidence = np.full(contract.landmark_count, 0.75)
        rows = prediction_io.build_prediction_rows(
            subject_id="P0001",
            side="left",
            model_name="residual_unet_2d",
            predicted_pixels=predicted_pixels,
            confidence=confidence,
            contract=contract,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "nested"
                / "xz_predictions.csv"
            )

            prediction_io.write_prediction_rows(rows, output_path)

            self.assertTrue(output_path.is_file())
            with output_path.open(newline="", encoding="utf-8") as input_file:
                reader = csv.DictReader(input_file)
                saved_rows = list(reader)
                fieldnames = reader.fieldnames

        self.assertEqual(
            fieldnames,
            prediction_io.PREDICTION_FIELDNAMES,
        )
        self.assertEqual(len(saved_rows), contract.landmark_count)
        self.assertFalse(
            any(field.startswith("gt_") for field in fieldnames)
        )
        self.assertEqual(saved_rows[0]["subject_id"], "P0001")
        self.assertEqual(saved_rows[0]["side"], "left")
        self.assertEqual(saved_rows[0]["landmark_index"], "0")
        self.assertEqual(saved_rows[0]["model_name"], "residual_unet_2d")
        self.assertAlmostEqual(float(saved_rows[0]["pred_x_mm"]), 15.0)
        self.assertAlmostEqual(float(saved_rows[0]["pred_z_mm"]), 25.0)
        self.assertAlmostEqual(float(saved_rows[0]["confidence"]), 0.75)

    def test_rejects_wrong_predicted_pixel_count(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )
        confidence = np.ones(contract.landmark_count)

        for landmark_count in (84, 86):
            predicted_pixels = np.zeros((landmark_count, 2))

            with self.subTest(landmark_count=landmark_count):
                with self.assertRaisesRegex(
                    ValueError,
                    (
                        rf"predicted_pixels must have shape "
                        rf"\({contract.landmark_count}, 2\), "
                        rf"got \({landmark_count}, 2\)"
                    ),
                ):
                    prediction_io.build_prediction_rows(
                        subject_id="P0001",
                        side="left",
                        model_name="residual_unet_2d",
                        predicted_pixels=predicted_pixels,
                        confidence=confidence,
                        contract=contract,
                    )

    def test_rejects_wrong_confidence_shape(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )

        predicted_pixels = np.zeros(
            (contract.landmark_count, 2)
        )

        invalid_confidences = (
            ("missing", np.ones(84)),
            ("extra", np.ones(86)),
            ("batched", np.ones((1, 85))),
        )

        expected_shape = (contract.landmark_count,)

        for case_name, confidence in invalid_confidences:
            expected_message = (
                f"confidence must have shape {expected_shape}, "
                f"got {confidence.shape}"
            )

            with self.subTest(case=case_name):
                with self.assertRaisesRegex(
                    ValueError,
                    re.escape(expected_message),
                ):
                    prediction_io.build_prediction_rows(
                        subject_id="P0001",
                        side="left",
                        model_name="residual_unet_2d",
                        predicted_pixels=predicted_pixels,
                        confidence=confidence,
                        contract=contract,
                    )

    def test_rejects_non_finite_predicted_pixels(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )

        valid_predicted_pixels = np.zeros(
            (contract.landmark_count, 2),
            dtype=float,
        )
        confidence = np.ones(
            (contract.landmark_count,),
            dtype=float,
        )

        invalid_values = (
            ("nan", np.nan),
            ("positive_infinity", np.inf),
            ("negative_infinity", -np.inf),
        )

        expected_message = (
            "predicted_pixels must contain only finite values"
        )

        for case_name, invalid_value in invalid_values:
            predicted_pixels = valid_predicted_pixels.copy()
            predicted_pixels[0, 0] = invalid_value

            with self.subTest(case=case_name):
                with self.assertRaisesRegex(
                    ValueError,
                    re.escape(expected_message),
                ):
                    prediction_io.build_prediction_rows(
                        subject_id="P0001",
                        side="left",
                        model_name="residual_unet_2d",
                        predicted_pixels=predicted_pixels,
                        confidence=confidence,
                        contract=contract,
                    )

    def test_rejects_non_finite_confidence(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )

        predicted_pixels = np.zeros(
            (contract.landmark_count, 2),
            dtype=float,
        )
        valid_confidence = np.ones(
            (contract.landmark_count,),
            dtype=float,
        )

        invalid_values = (
            ("nan", np.nan),
            ("positive_infinity", np.inf),
            ("negative_infinity", -np.inf),
        )

        expected_message = (
            "confidence must contain only finite values"
        )

        for case_name, invalid_value in invalid_values:
            confidence = valid_confidence.copy()
            confidence[0] = invalid_value

            with self.subTest(case=case_name):
                with self.assertRaisesRegex(
                    ValueError,
                    re.escape(expected_message),
                ):
                    prediction_io.build_prediction_rows(
                        subject_id="P0001",
                        side="left",
                        model_name="residual_unet_2d",
                        predicted_pixels=predicted_pixels,
                        confidence=confidence,
                        contract=contract,
                    )

    def test_rejects_confidence_outside_unit_interval(self):
        contract = ProjectionDatasetContract(
            canonical_bbox_min=(0.0, 1.0, 10.0),
            canonical_bbox_max=(30.0, 2.0, 40.0),
            image_size=(3, 5),
        )

        predicted_pixels = np.zeros(
            (contract.landmark_count, 2),
            dtype=float,
        )
        valid_confidence = np.full(
            (contract.landmark_count,),
            0.5,
            dtype=float,
        )

        invalid_values = (
            ("below_zero", -0.01),
            ("above_one", 1.01),
        )

        expected_message = (
            "confidence values must be between 0.0 and 1.0"
        )

        for case_name, invalid_value in invalid_values:
            confidence = valid_confidence.copy()
            confidence[0] = invalid_value

            with self.subTest(case=case_name):
                with self.assertRaisesRegex(
                    ValueError,
                    re.escape(expected_message),
                ):
                    prediction_io.build_prediction_rows(
                        subject_id="P0001",
                        side="left",
                        model_name="residual_unet_2d",
                        predicted_pixels=predicted_pixels,
                        confidence=confidence,
                        contract=contract,
                    )


if __name__ == "__main__":
    unittest.main()
