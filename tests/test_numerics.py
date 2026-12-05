"""Regression checks for the compiled HH equations and diffusion step convention."""
import unittest

import numpy as np
import torch

from a2 import hh
from a2.calibration import calibrated_bounds, depth_cutoffs
from a2.data import condition
from a2.models import to_conductance, to_latent, transport


class NumericsTest(unittest.TestCase):
    def test_one_feature_keeps_array_batch_shape(self):
        x = np.arange(21).reshape(3, 7)
        np.testing.assert_equal(condition(x, "spikes"), [[0], [7], [14]])
        np.testing.assert_equal(condition(x, "full"), x)

    def test_conformal_cutoff_includes_ties_and_prior_edges(self):
        draws = np.tile([[1., 1.], [2., 2.], [4., 4.], [5., 5.]], (9, 1, 1))
        truth = np.tile([2., 4.], (9, 1))
        truth[0] = [0.6, 1.]
        cutoffs = depth_cutoffs(draws, truth)
        np.testing.assert_equal(cutoffs, [0, 1])
        lo, hi = calibrated_bounds(draws[:1], cutoffs)
        np.testing.assert_equal(lo[0], [hh.LOW[0], 1.])
        np.testing.assert_equal(hi[0], [hh.HIGH[0], 5.])

    def test_hh_features_match_pinned_tutorial(self):
        # Values produced by the unmodified v0.26.1 HH_helper_functions.py.
        ref = [5., -70.46651077798714, 0.07155058630932865, -56.455239499539275,
               375.08805361427414, 3.7051667813459943, 18.333998798915538]
        v = hh.simulate((50., 5.), 7)
        self.assertEqual(v.shape, (12001,))
        np.testing.assert_allclose(hh.summarize(v), ref, rtol=1e-8, atol=1e-8)

    def test_conductance_coordinates_roundtrip(self):
        theta = torch.tensor([[1.0, 0.01], [50., 5.], [79.9, 14.9]], dtype=torch.double)
        torch.testing.assert_close(to_conductance(to_latent(theta)), theta)

    def test_one_step_uses_one_reverse_update(self):
        class ConstantField:
            mean_base, std_base = 2., 3.

            def solve_schedule(self, n):
                return torch.linspace(1., 0., n)

            def ode_fn(self, state, condition, t):
                return condition.expand_as(state)

        z, context = torch.ones((3, 2)), torch.tensor([0.5, 2.])
        for steps in [1, 4]:
            torch.testing.assert_close(transport(ConstantField(), z, context, steps), 2 + 3 * z - context)
