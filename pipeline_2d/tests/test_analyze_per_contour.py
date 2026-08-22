import math
import unittest

from pipeline_2d.analyze_per_contour import summarize_per_contour
from pipeline_2d.prediction_io import contour_for_index


CONTOUR_RESIDUALS = {
    "outer_helix": (3.0, 4.0),
    "concha": (1.0, 0.0),
    "inner_helix": (0.0, 2.0),
    "sup_antihelix": (1.0, 1.0),
}


def make_complete_ear() -> list[dict]:
    rows = []
    for landmark_index in range(85):
        contour = contour_for_index(landmark_index)
        residual_x, residual_z = CONTOUR_RESIDUALS[contour]
        rows.append({
            "subject_id": "P0001",
            "side": "left",
            "landmark_index": landmark_index,
            "contour": contour,
            "pred_x_mm": 10.0 + residual_x,
            "pred_z_mm": 20.0 + residual_z,
            "gt_x_mm": 10.0,
            "gt_z_mm": 20.0,
        })
    return rows


class AnalyzePerContourTests(unittest.TestCase):
    def test_calculates_axis_and_euclidean_errors_by_contour(self):
        summaries = summarize_per_contour(make_complete_ear())
        by_contour = {row["contour"]: row for row in summaries}

        self.assertEqual(by_contour["outer_helix"]["n_landmarks"], 25)
        self.assertEqual(by_contour["concha"]["n_landmarks"], 30)
        self.assertEqual(by_contour["inner_helix"]["n_landmarks"], 20)
        self.assertEqual(by_contour["sup_antihelix"]["n_landmarks"], 10)
        self.assertAlmostEqual(by_contour["outer_helix"]["mean_xz_error_mm"], 5.0)
        self.assertAlmostEqual(by_contour["concha"]["mean_abs_x_mm"], 1.0)
        self.assertAlmostEqual(by_contour["inner_helix"]["mean_abs_z_mm"], 2.0)

        expected_overall = (
            25 * 5.0 + 30 * 1.0 + 20 * 2.0 + 10 * math.sqrt(2.0)
        ) / 85
        self.assertEqual(by_contour["overall"]["n_landmarks"], 85)
        self.assertAlmostEqual(
            by_contour["overall"]["mean_xz_error_mm"],
            expected_overall,
        )

    def test_rejects_a_contour_label_that_disagrees_with_landmark_index(self):
        rows = make_complete_ear()
        rows[0]["contour"] = "concha"

        with self.assertRaisesRegex(ValueError, "expected 'outer_helix'"):
            summarize_per_contour(rows)

    def test_rejects_duplicate_semantic_keys(self):
        rows = make_complete_ear()
        rows.append(rows[0].copy())

        with self.assertRaisesRegex(ValueError, "duplicate prediction key"):
            summarize_per_contour(rows)


if __name__ == "__main__":
    unittest.main()
