import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from a2.joint_input_data import ART, DOC, HIGH, LOW, NW, PRE, WIDTH, drive, features, recording
from a2.joint_input_eval import DRAWS, PROBES, intervention, rate_combinations, sample_voltage
from a2.joint_input_fit import SEEDS, digest, input_view


class JointInputTests(unittest.TestCase):
    def test_shared_events_vanish_even_with_voltage_noise(self):
        u = np.array([0.3, 0.6, 0.8, 0.25, 0.15, 0.2, 0.55])
        base, paired, events = recording(u, 61677, common_rate=200)
        self.assertGreater(events.sum(), 0)
        np.testing.assert_array_equal(base, paired)
        np.testing.assert_array_equal(base, recording(u, 61677))
        self.assertEqual(base.shape, (2121,))

    def test_kinetic_shift_preserves_single_event_charge(self):
        ones = np.zeros(2 * NW, dtype=int)
        ones[10] = 1
        zero = np.zeros_like(ones)
        blank = drive(zero, zero)
        for e, i in ((ones, zero), (zero, ones)):
            original = drive(e, i) - blank
            shifted = drive(e, i, mismatch=True) - blank
            self.assertAlmostEqual(original.sum(), shifted.sum(), places=8)
            self.assertFalse(np.array_equal(original, shifted))

    def test_spikes_stay_in_their_own_window(self):
        voltage = np.full(PRE + 2 * WIDTH + 1, -65.0)
        voltage[PRE + 25] = 20
        voltage[PRE + WIDTH + 44] = voltage[PRE + WIDTH + 333] = 12
        _, spikes = features(voltage)
        np.testing.assert_array_equal(spikes[[0, 5]], [1, 2])
        with self.assertRaises(ValueError):
            features(voltage[::2])

    def test_only_privileged_view_contains_true_rates(self):
        inputs = {"full": np.ones((2, 42), np.float32), "spikes": np.ones((2, 10), np.float32)}
        for name, key in (
            ("one-step", "full"),
            ("scratch", "full"),
            ("blind-cell", "full"),
            ("spikes-only", "spikes"),
        ):
            self.assertIs(input_view(inputs, name), inputs[key])
        with self.assertRaises(KeyError):
            input_view(inputs, "known-rates")
        inputs["unit"] = np.arange(14).reshape((2, 7))
        np.testing.assert_array_equal(
            input_view(inputs, "known-rates")[:, -4:], inputs["unit"][:, 3:]
        )
        np.testing.assert_array_equal(
            rate_combinations(np.array([1, 2, 3, 500, 400, 600, 700])), [100, -100, 900, 1300]
        )

    def test_square_pulse_samples_all_abc_ranks(self):
        unit = np.broadcast_to(np.arange(DRAWS)[None, :, None] / (DRAWS - 1), (PROBES, DRAWS, 7))
        with patch("a2.joint_input_eval.probe", side_effect=lambda cell, seed: cell[0]):
            result = intervention(unit, np.zeros(PROBES))
        ranks = (result["counts"] - LOW[0]) * (DRAWS - 1) / (HIGH[0] - LOW[0])
        self.assertTrue(all(len(np.unique(row)) == 16 for row in ranks))
        self.assertEqual(set(np.rint(ranks).astype(int).ravel()), set(range(DRAWS)))

    def test_archived_scores_and_interventions(self):
        report = json.loads((DOC / "results.json").read_text())
        with np.load(DOC / "scores.npz") as scores, np.load(DOC / "probe-all-counts.npz") as probes:
            es = scores["test/one-step/joint_energy"]
            self.assertEqual(es.shape, (3, 1024))
            self.assertAlmostEqual(es.mean(), report["test"]["one-step"]["joint_energy"])
            np.testing.assert_array_equal(scores["probe/truth"], probes["truth"])
            error = np.abs(np.median(probes["one-step"], axis=2) - probes["truth"]).mean()
            replay = json.loads((DOC / "probe-all.json").read_text())
            self.assertAlmostEqual(error, replay["one-step"]["ae"])

    def test_voltage_only_sampler_and_released_checkpoints(self):
        torch.set_num_threads(1)
        expected = json.loads((DOC / "freeze.json").read_text())["models"]
        for seed in SEEDS:
            self.assertEqual(digest(ART / f"joint-{seed}.pt"), expected[str(seed)])
        voltage = recording(np.full(7, 0.5), 19)
        samples = sample_voltage(voltage, draws=11)
        self.assertEqual(samples.shape, (11, 7))
        self.assertTrue(((LOW <= samples) & (samples <= HIGH)).all())
        np.testing.assert_array_equal(samples, sample_voltage(voltage, draws=11))


if __name__ == "__main__":
    unittest.main()
