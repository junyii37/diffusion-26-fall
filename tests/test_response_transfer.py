import unittest

import numpy as np
import torch

from a2 import hh
from a2.active_data import parameters
from a2.response_transfer import DT, context, spike
from a2.spectral_fit import load_encoder


class ResponseTransferTest(unittest.TestCase):
    def test_short_pulses_match_the_existing_integrator(self):
        rng = np.random.default_rng(29391)
        for _ in range(1000):
            p = parameters(rng.random(5))
            duration = int(rng.choice([2, 5, 10]))
            amp = rng.uniform(90, 2430)
            on, off = round(duration / DT), round(15 / DT)
            current = np.r_[np.full(on, 100 * amp / p[4]), np.zeros(off + 1)]
            v = hh._integrate(
                p[0],
                p[1],
                current,
                np.zeros(on + off),
                DT,
                -70.0,
                p[2],
                p[3],
                600.0,
                -60.0,
                0.0,
                -70.0,
            )
            self.assertEqual(np.any(v >= -10.0), spike(p, amp, duration))

    def test_hidden_observations_cannot_change_representation(self):
        from a2.active_data import ART

        net = load_encoder()
        order = torch.load(ART / "spectral-policy.pt", weights_only=True)["fixed"][:3]
        x = net.center.numpy()[None].copy()
        observed = context(net, {"f": x})
        x[:, np.setdiff1d(np.arange(9), order)] = np.nan
        np.testing.assert_array_equal(observed, context(net, {"f": x}))


if __name__ == "__main__":
    unittest.main()
