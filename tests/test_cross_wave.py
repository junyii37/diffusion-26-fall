import json
import unittest

import numpy as np

from a2 import hh
from a2.active_data import parameters
from a2.cross_wave_data import DOC
from a2.cross_wave_time import crossing
from a2.response_transfer import DT, first_spike


class CrossWaveTests(unittest.TestCase):
    def test_new_pulses_use_the_same_units_and_clock_as_reference(self):
        rng = np.random.default_rng(3031)
        for width in (3.5, 50):
            for p in parameters(rng.uniform(size=(24, 5))):
                amp = rng.uniform(50, 2000)
                count = round((width + 4) / DT)
                cur = np.zeros(count)
                cur[: round(width / DT)] = 100 * amp / p[4]
                v = hh._integrate(
                    *p[:2],
                    cur,
                    np.zeros(count),
                    DT,
                    -70.0,
                    p[2],
                    p[3],
                    600.0,
                    -60.0,
                    0.0,
                    -70.0,
                )
                rises = np.flatnonzero((v[:-1] < -10) & (v[1:] >= -10)) + 1
                expected = rises[0] * DT if len(rises) else np.inf
                self.assertEqual(expected, first_spike(p, amp, width, 4 - DT))

    def test_label_excludes_the_right_boundary_and_includes_onset(self):
        self.assertEqual(crossing(np.array([-70, 0, -70]), 1, 2, 0.25), 0)
        self.assertTrue(np.isinf(crossing(np.array([-70, -70, 0]), 1, 2, 0.25)))

    def test_three_anchor_sources_never_overlap_query_voltages(self):
        cells = json.loads((DOC / "design.json").read_text())["cells"]
        with np.load(DOC / "observations.npz") as obs:
            self.assertEqual(set(obs.files), {"voltage", "counts"})
            self.assertEqual(obs["voltage"].shape, (len(cells), 3, 2121))
        for c in cells:
            anchor = {r["v_file"] for r in c["anchors"]}
            held = {r["v_file"] for r in c["targets"]}
            self.assertEqual(len(anchor), 3)
            self.assertTrue(anchor.isdisjoint(held))


if __name__ == "__main__":
    unittest.main()
