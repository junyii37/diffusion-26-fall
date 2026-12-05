import unittest

import numpy as np
import torch

from a2 import hh
from a2.analytic_benchmark import SIGMA, exact
from a2.consistency import MIN, ConsistencyNet
from a2.extended_evaluation import Neighbors, posterior_metrics
from a2.extended_models import energy_loss


class ExtensionTest(unittest.TestCase):
    def test_energy_and_numpy_metric_agree_in_unit_coordinates(self):
        rng = np.random.default_rng(132)
        u = rng.uniform(size=(5, 16, 2))
        y = rng.uniform(size=(5, 2))
        span = hh.HIGH - hh.LOW
        e, c, w, s = posterior_metrics(hh.LOW + span * u, hh.LOW + span * y)
        np.testing.assert_allclose(e, energy_loss(torch.from_numpy(u), torch.from_numpy(y)).numpy())
        self.assertEqual((c.shape, w.shape, s.shape), ((5, 2),) * 3)

    def test_analytic_oracle_has_required_moments(self):
        rng = np.random.default_rng(996)
        x = np.array([[2.0, -0.8]])
        noise = rng.normal(size=(1, 65536, 2))
        draws = exact(x, noise, rng.choice([-1, 1], size=noise.shape[:2]))[0]
        mu = x[0] / (1 + SIGMA**2)
        variance = SIGMA**2 / (1 + SIGMA**2)
        np.testing.assert_allclose(draws.mean(0), [0, mu[1]], atol=0.02)
        np.testing.assert_allclose(draws.var(0), [mu[0] ** 2 + variance, variance], atol=0.03)
        self.assertLess(abs((draws[:, 0] > 0).mean() - 0.5), 0.01)

    def test_local_adjustment_handles_constant_columns(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(256, 7))
        x[:, 0] = 5
        theta = rng.uniform(hh.LOW, hh.HIGH, (256, 2))
        post = Neighbors(x, theta).sample("ABC-Reg128", x[:3], 16, rng)
        self.assertEqual(post.shape, (3, 16, 2))
        self.assertTrue(np.all((hh.LOW <= post) & (post <= hh.HIGH)))

    def test_consistency_boundary_is_identity(self):
        x = torch.randn(12, 7)
        z = torch.randn(12, 2)
        result = ConsistencyNet(x)(z, x, torch.full((len(x), 1), MIN))
        torch.testing.assert_close(result, z, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
