"""Numerical regression tests for the tracking and prediction core.

Run with: python3 -m unittest discover -s tests -v
"""

import unittest

import numpy as np

import bingo_tracking as bt


class LandingPredictionTests(unittest.TestCase):
    def test_ballistic_landing_matches_analytic_solution(self):
        p = np.array([0.0, 0.0, 1.0])
        v = np.array([2.0, -1.0, 0.0])
        radius = 0.033

        result = bt.landing_from_state(p, v, k=0.0, r=radius)

        expected_time = np.sqrt(2.0 * (p[2] - radius) / bt.G)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["t_land"], expected_time, delta=2e-4)
        self.assertAlmostEqual(result["x"], v[0] * expected_time, delta=2e-4)
        self.assertAlmostEqual(result["y"], v[1] * expected_time, delta=2e-4)

    def test_catch_height_is_reported_before_landing(self):
        result = bt.landing_from_state(
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            k=0.0,
            r=0.033,
            catch_h=0.5,
        )

        self.assertIsNotNone(result)
        self.assertIn("t_c", result)
        self.assertLess(result["t_c"], result["t_land"])
        self.assertAlmostEqual(result["x_c"], result["t_c"], delta=1e-9)

    def test_drag_reduces_horizontal_travel(self):
        p = [0.0, 0.0, 1.0]
        v = [5.0, 0.0, 0.0]

        ballistic = bt.landing_from_state(p, v, k=0.0)
        drag = bt.landing_from_state(p, v, k=0.2)

        self.assertIsNotNone(ballistic)
        self.assertIsNotNone(drag)
        self.assertLess(drag["x"], ballistic["x"])

    def test_ball_already_at_floor_returns_immediate_landing(self):
        result = bt.landing_from_state([1.0, 2.0, 0.02], [0.0, 0.0, -1.0])

        self.assertEqual(result["t_land"], 0.0)
        self.assertEqual(result["x"], 1.0)
        self.assertEqual(result["y"], 2.0)


class KalmanBallTests(unittest.TestCase):
    def test_prediction_applies_gravity(self):
        kf = bt.KalmanBall(
            t=0.0,
            p=np.array([0.0, 0.0, 1.0]),
            v=np.array([1.0, 0.0, 0.0]),
            sigma_p=0.02,
            sigma_v=0.1,
        )

        kf.predict(0.1, sigma_acc=1.0)

        self.assertAlmostEqual(kf.p[0], 0.1, places=10)
        self.assertAlmostEqual(kf.p[2], 1.0 - 0.5 * bt.G * 0.1 ** 2, places=10)
        self.assertAlmostEqual(kf.v[2], -bt.G * 0.1, places=10)

    def test_joseph_update_preserves_symmetric_positive_covariance(self):
        kf = bt.KalmanBall(
            t=0.0,
            p=np.array([0.0, 0.0, 1.0]),
            v=np.array([1.0, 0.0, 0.0]),
            sigma_p=0.1,
            sigma_v=0.5,
        )
        kf.predict(0.05, sigma_acc=2.0)
        kf.update(np.array([0.06, 0.0, 0.99]), sigma_m=0.03)

        self.assertTrue(np.allclose(kf.P, kf.P.T, atol=1e-12))
        self.assertGreaterEqual(float(np.linalg.eigvalsh(kf.P).min()), -1e-12)
        self.assertTrue(np.all(np.isfinite(kf.x)))


if __exec__:
    pass
