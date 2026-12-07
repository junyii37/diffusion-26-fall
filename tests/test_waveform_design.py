import unittest

import numpy as np

from a2.closed_loop_synapse import voltage, voltage_with_current
from a2.joint_input_data import N0
from a2.waveform_data import ACTIONS, CURRENTS
from a2.waveform_eval import decisions, expected_losses
from a2.waveform_fit import context
from a2.waveform_joint import combine
from a2.waveform_repeats import across_trials


class WaveformDesignTest(unittest.TestCase):
    def test_energy_matching_and_legacy_step(self):
        for a, current in zip(ACTIONS, CURRENTS[1:], strict=True):
            self.assertTrue(np.all(current[:N0] == 0))
            self.assertTrue(np.all(current[N0:] ** 2 == a[0] ** 2))
        x = np.zeros(N0 + 50)
        cell = np.array([34, 8, 0.12])
        np.testing.assert_array_equal(
            voltage(cell, x, x, 3, x), voltage_with_current(cell, x, x, CURRENTS[0][: len(x)], x)
        )

    def test_only_selected_observations_enter_the_posterior(self):
        rng = np.random.default_rng(841)
        f = rng.normal(size=(3, 9, 44)).astype(np.float32)
        act = np.array([-1, 0, 7])
        before = context(f, act)
        for i, a in enumerate(act):
            for j in range(1, 9):
                if j != a + 1:
                    f[i, j] = 100
        np.testing.assert_array_equal(before, context(f, act))
        self.assertFalse(before[0, 44:88].any())
        with self.assertRaises(ValueError):
            context(f, 8)

    def test_policy_uses_only_first_trace_and_shuffle_preserves_frequencies(self):
        leaves = np.ones((3, 8))
        leaves[1, 4] = leaves[2, 7] = 0
        policy = {
            "roots": np.array([0]),
            "left": np.array([1, -1, -1]),
            "right": np.array([2, -1, -1]),
            "feature": np.array([0, -2, -2]),
            "threshold": np.zeros(3),
            "values": leaves,
            "fixed": np.arange(8),
        }
        first = np.zeros((8, 44))
        first[4:, 0] = 1
        result = decisions(policy, first, np.random.default_rng(12))
        np.testing.assert_array_equal(result["adaptive"], [4] * 4 + [7] * 4)
        np.testing.assert_array_equal(np.sort(result["adaptive"]), np.sort(result["shuffled"]))
        self.assertTrue(np.all(result["fixed"] == 0))
        with self.assertRaises(ValueError):
            expected_losses(policy, np.full(44, np.nan))

    def test_repeated_trial_selection_cannot_see_scoring_repeat(self):
        costs = np.array([[2.0, 1.0], [1.0, 2.0]])
        expected = np.array([1, 0])
        held = np.array([[0.1, 0.3], [0.5, 0.6]])
        for final in [held, held[:, ::-1]]:
            selected, result = across_trials(costs, costs, final, np.zeros(2, int), expected)
            np.testing.assert_array_equal(selected, expected)
            self.assertAlmostEqual(result["prior_trials"], np.mean(final[np.arange(2), expected]))

    def test_balanced_objective_uses_frozen_scales(self):
        scores = np.ones((3, 9, 3))
        result = combine({"diffusion": scores * 2, "mechanism": scores * 3}, [4, 6])
        np.testing.assert_array_equal(result[:, :, 0], 0.5)
