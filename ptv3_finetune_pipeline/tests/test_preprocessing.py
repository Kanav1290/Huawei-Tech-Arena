import unittest

import numpy as np

from ptv3_finetune_pipeline.preprocessing import (
    MeshFeatures,
    Ptv3PreprocessConfig,
    deterministic_sample,
    prepare_ear_features,
    restore_predictions_to_mesh_frame,
)


class Ptv3PreprocessingTests(unittest.TestCase):
    def setUp(self):
        left_vertices = np.array([
            [0.0, 60.0, 0.0],
            [1.0, 61.0, 1.0],
            [2.0, 62.0, 2.0],
        ])
        right_vertices = left_vertices.copy()
        right_vertices[:, 1] *= -1.0
        left_normals = np.tile([0.0, 1.0, 0.0], (3, 1))
        right_normals = np.tile([0.0, -1.0, 0.0], (3, 1))
        self.features = MeshFeatures(
            vertices=np.vstack([left_vertices, right_vertices]),
            normals=np.vstack([left_normals, right_normals]),
            curvature=np.arange(6, dtype=float) % 3,
        )
        self.config = Ptv3PreprocessConfig(
            pre_sample_count=3,
            min_crop_points=1,
        )

    def test_left_and_reflected_right_use_the_same_canonical_geometry(self):
        left = prepare_ear_features(
            self.features,
            subject_id="P0001",
            side="left",
            config=self.config,
        )
        right = prepare_ear_features(
            self.features,
            subject_id="P0001",
            side="right",
            config=self.config,
        )

        np.testing.assert_allclose(left.points, right.points)
        np.testing.assert_allclose(left.centroid, right.centroid)
        self.assertAlmostEqual(left.scale, right.scale)
        self.assertFalse(left.used_fallback_crop)
        self.assertFalse(right.used_fallback_crop)

    def test_restores_right_y_to_the_original_mesh_frame(self):
        right = prepare_ear_features(
            self.features,
            subject_id="P0001",
            side="right",
            config=self.config,
        )
        restored = restore_predictions_to_mesh_frame(
            np.zeros((1, 3)),
            right,
        )

        np.testing.assert_allclose(restored[0], [1.0, -61.0, 1.0])

    def test_random_presampling_is_deterministic_for_a_fixed_seed(self):
        points = np.arange(70, dtype=float).reshape(10, 7)
        first = deterministic_sample(points, count=5, seed=123)
        second = deterministic_sample(points, count=5, seed=123)

        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
