import unittest
from unittest.mock import patch

import numpy as np

from a2.cross_current_data import split
from a2.cross_current_predict import BUDGET, POP, calibrate_curve, evolve, linear
from a2.cross_current_score import masks, regression_features


class CrossCurrentTests(unittest.TestCase):
    def test_amplitude_split_disjoint_with_extrapolation(self):
        for n in range(6, 75):
            cal, hold = split(n)
            self.assertEqual(len(set(cal)), 3)
            self.assertTrue(np.array_equal(np.sort(np.r_[cal, hold]), np.arange(n)))
            self.assertTrue((hold > cal[-1]).any())
            self.assertTrue((hold < cal[-1]).any())

    def test_residual_hits_anchors_and_holds_boundary(self):
        x = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0])
        cal = np.array([0, 2, 4])
        obs = np.array([0, 10, 20])
        raw = np.arange(len(x), dtype=float)
        corr = calibrate_curve(raw, x, cal, obs)
        np.testing.assert_equal(corr[cal], obs)
        self.assertEqual(corr[-1] - raw[-1], obs[-1] - raw[cal[-1]])

    def test_empirical_features_independent_of_hidden_counts(self):
        cal, h = split(12)
        c = dict(cal=cal, held=h, x=np.arange(1.0, 13), y=np.arange(12.0))
        p = {"linear": linear(c["x"], c["x"][cal], c["y"][cal]), "DE-diffusion-96+residual": np.zeros(12)}
        f, s = regression_features(c, p, True)
        c["y"][h] += 5000
        altered, scale = regression_features(c, p, True)
        np.testing.assert_equal(altered, f)
        self.assertEqual(scale, s)
        self.assertEqual(len(masks(c)["all"]), 9)

    def test_optimizer_consumes_same_budget_and_keeps_best(self):
        rng = np.random.default_rng(986)
        with patch(
            "a2.cross_current_predict.curve", side_effect=lambda p, x, s: np.full(len(x), p.mean())
        ) as sim:
            hist = evolve(rng.random((POP, 9)), [0.2, 0.5, 0.7], np.ones(3) * 0.5, [1, 2, 3], rng)
        self.assertEqual(sim.call_count, BUDGET)
        self.assertEqual(sorted(hist), [16, 48, 96])
        self.assertTrue(np.all(np.diff([hist[b][1] for b in sorted(hist)]) <= 0))


if __name__ == "__main__":
    unittest.main()
