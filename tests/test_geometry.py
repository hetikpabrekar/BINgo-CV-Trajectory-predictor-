"""Synthetic regression tests for stereo geometry and the floor-frame transform."""

import unittest

import cv2
import numpy as np

import bingo_split_common as bc


class StereoGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array(
            [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.R = np.eye(3, dtype=np.float64)
        self.T = np.array([-0.2, 0.0, 0.0], dtype=np.float64)
        self.calib = bc.Calibration(
            K0=self.K,
            d0=np.zeros((5, 1), dtype=np.float64),
            K1=self.K,
            d1=np.zeros((5, 1), dtype=np.float64),
            R=self.R,
            T=self.T,
            size=(1280, 720),
            square_m=0.044,
        )

    def test_triangulation_recovers_synthetic_point(self):
        point_cam0 = np.array([0.2, -0.1, 3.0], dtype=np.float64)
        point_cam1 = self.R @ point_cam0 + self.T

        pixel0, _ = cv2.projectPoints(
            point_cam0.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.calib.d0
        )
        pixel1, _ = cv2.projectPoints(
            point_cam1.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.calib.d1
        )

        reconstructed, reprojection_error = bc.triangulate(
            self.calib, pixel0.reshape(1, 2), pixel1.reshape(1, 2)
        )

        self.assertTrue(np.allclose(reconstructed[0], point_cam0, atol=1e-6))
        self.assertLess(float(reprojection_error[0]), 1e-6)

    def test_parallel_rays_are_marked_invalid(self):
        pixel = np.array([[640.0, 360.0]], dtype=np.float64)

        reconstructed, reprojection_error = bc.triangulate(self.calib, pixel, pixel)

        self.assertFalse(np.all(np.isfinite(reconstructed[0])))
        self.assertFalse(np.isfinite(reprojection_error[0]))

    def test_world_frame_maps_camera_point_to_floor_coordinates(self):
        rotation = np.eye(3, dtype=np.float64)
        translation = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        world = bc.WorldFrame(rotation, translation)

        x, y, height = world.to_xyh(np.array([[2.0, 4.0, 2.0]]))

        self.assertAlmostEqual(float(x[0]), 1.0)
        self.assertAlmostEqual(float(y[0]), 2.0)
        self.assertAlmostEqual(float(height[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
