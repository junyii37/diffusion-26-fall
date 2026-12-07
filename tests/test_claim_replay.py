import json
import unittest

import numpy as np

from a2 import hh
from a2.active_data import parameters
from a2.claim_recordings import DOC
from a2.claim_replay import count_response, gate_table
from a2.response_transfer import DT


class ClaimReplayTests(unittest.TestCase):
    def test_archive_contains_only_the_three_observed_sweeps(self):
        cells = json.loads((DOC / "recordings.json").read_text())
        with np.load(DOC / "three-observations.npz") as z:
            self.assertEqual(set(z.files), {"voltage", "counts"})
            self.assertEqual(z["voltage"].shape, (len(cells), 3, 2121))
        for cell in cells:
            anchor = {(r["file"], r["sweep"]) for r in cell["anchors"]}
            held = {(r["file"], r["sweep"]) for r in cell["targets"]}
            self.assertTrue(anchor.isdisjoint(held))

    def test_voltage_windows_match_reference_time_grid(self):
        tab = gate_table()
        p = parameters(np.full(5, 0.5))
        for amp in (-360.0, 0.0, 360.0, 1080.0):
            cur = np.r_[np.zeros(1000), np.full(9600, 100 * amp / p[4])]
            exact = hh._integrate(
                *p[:2],
                cur,
                np.zeros(len(cur)),
                DT,
                -70.0,
                p[2],
                p[3],
                600.0,
                -60.0,
                0.0,
                -70.0,
            )
            bins = np.zeros(24)
            count = count_response(p, amp, tab, bins)
            self.assertEqual(
                count, int(((exact[999:-1] < -10) & (exact[1000:] >= -10)).sum())
            )
            np.testing.assert_allclose(
                bins, exact[1000::5].reshape(24, 80).mean(1), atol=0.02, rtol=0
            )
