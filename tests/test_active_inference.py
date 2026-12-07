import unittest

import numpy as np
import torch

from a2.accuracy_budget import forced, time_table
from a2.active_data import prefix_features
from a2.active_replay import StreamingController, surface
from a2.joint_input_data import PRE, WIDTH
from a2.sequential_posterior import read_context
from a2.sequential_stop import quantile, stop
from a2.spectral_fit import load_encoder
from a2.spectral_online import PulseSession


class ActiveInferenceTest(unittest.TestCase):
    def test_early_decision_is_causal(self):
        from a2.active_data import ART

        v = np.random.default_rng(211).normal(-70, 1, PRE + 2 * WIDTH + 1)
        end = PRE + 3
        altered = v.copy()
        altered[end:] = np.nan
        np.testing.assert_array_equal(prefix_features(altered, 0.5), prefix_features(v[:end], 0.5))
        a = StreamingController(ART, 17).decide(v, 0.5)
        b = StreamingController(ART, 17).decide(v[:end], 0.5)
        for l, r in zip(a, b, strict=True):
            np.testing.assert_array_equal(l, r)
        with self.assertRaises(ValueError):
            prefix_features(v[: end - 1], 0.5)

    def test_online_matches_only_revealed_sweeps(self):
        torch.set_num_threads(1)
        online = PulseSession("direct", "adaptive", 5)
        enc = load_encoder()
        rng = np.random.default_rng(5)
        f = enc.center.numpy() + 0.15 * enc.scale.numpy() * rng.normal(size=enc.center.shape)
        # Replacing unqueried outcomes with NaNs in the incoming stream never passes them to the session.
        hidden = np.full_like(f, np.nan)
        while not online.done:
            act = online.action
            hidden[act] = f[act]
            out = online.observe_features(hidden[act])
            mask = online.seen
            visible = np.where(mask.numpy().T, hidden, 0).astype(np.float32)
            with torch.inference_mode():
                p = enc.direct(enc.aggregate(enc.embed(torch.from_numpy(visible)[None]), mask))[
                    0, 0
                ].sigmoid()
            self.assertAlmostEqual(out["p_sync"], float(p), places=5)
        self.assertLessEqual(out["shots"], 5)
        self.assertIsNone(out["next_pA"])
        with self.assertRaises(ValueError):
            online.observe_features(f[0])

    def test_context_masks_reserved_data(self):
        f = np.random.default_rng(37).normal(size=(4, 9, 5))
        mask = np.zeros((4, 9), bool)
        mask[:, :2] = True
        ref = read_context(f, mask)
        f[:, 2:] = np.nan
        np.testing.assert_array_equal(ref, read_context(f, mask))

    def test_forced_answers_and_recording_clock(self):
        p = np.array([[0.91, 0.21, 0.1], [0.55, 0.48, 0.49], [0.8, 0.11, 0.59]])
        t, pred = forced(p, 0.9)
        np.testing.assert_array_equal(t, [0, 2, 2])
        np.testing.assert_array_equal(pred, [True, False, True])
        timed = time_table(np.array([[[3.0, 7.0], [4.0, 6.0], [2.0, 0.0]]]), 3, 1)
        # Count decision overhead only on stages after an actual next-current choice.
        np.testing.assert_array_equal(timed[0], [533, 1074, 1612])

    def test_simultaneous_sets_and_morphology_units(self):
        self.assertEqual(quantile(np.array([0.1, 0.2, 0.3, 0.4]), 0.8), 0.4)
        self.assertEqual(quantile(np.array([0.1, 0.2, 0.3, 0.4]), 0.95), float("inf"))
        pred = np.zeros((2, 5, 3))
        pred[:, :, 0] = 0.5
        pred[0, 2:, 0] = 0.96
        t, ok, correct = stop(pred, {"label": np.array([1, 0])}, "class", 0.85, 0)
        np.testing.assert_array_equal(t, [3, 6])
        self.assertTrue(ok[0] and correct[0])
        toy = b"1 1 0 0 0 2 -1\n2 3 5 0 0 1 1\n"
        self.assertAlmostEqual(surface(toy)["soma_dendrite"], 22 * np.pi)


if __name__ == "__main__":
    unittest.main()
