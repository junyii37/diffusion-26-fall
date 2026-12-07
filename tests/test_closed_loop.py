import json
import unittest

import numpy as np
import torch

from a2 import hh
from a2.closed_loop import Controller, fast_information, information, interpolate, plan_two, suggest
from a2.closed_loop_data import Reveal, split_currents
from a2.closed_loop_eval import run_case
from a2.closed_loop_fit import ART, DOC, context
from a2.closed_loop_synapse import voltage
from a2.joint_input_data import N0, DT


class ClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.control = Controller(ART, 71)

    def test_history_encodes_silence_and_order(self):
        torch.testing.assert_close(context([0.2, 0.6], [0, 6]), context([0.6, 0.2], [6, 0]))
        self.assertFalse(torch.equal(context([0.2], [0]), context([0.2, 0.6], [0, 0])))

    def test_query_port_and_blind_evaluation(self):
        a = np.linspace(0.1, 1, 8)
        q, h = split_currents(a)
        y = np.arange(len(a)) ** 2
        port = Reveal(q, y)
        with self.assertRaises(ValueError):
            port.read(h[0])
        port.read(q[0])
        with self.assertRaises(ValueError):
            port.read(q[0])

        def replay(response):
            return run_case(self.control, a, q, h, lambda: Reveal(q, response), None, 112)

        ref = replay(y)
        y[h] += 100
        alt = replay(y)
        for key in ref:
            np.testing.assert_array_equal(ref[key], alt[key])
        paths = ref["choice"].astype(int)
        self.assertTrue(np.isin(paths, q).all())
        self.assertTrue((np.diff(np.sort(paths), axis=-1) > 0).all())

    def test_information_distinguishes_separation_from_count(self):
        same_high = np.full(128, 24.0)
        diverse = np.repeat([0.0, 6.0], 64)
        samples = np.stack([same_high, diverse], axis=1)
        mi = information(samples)
        self.assertAlmostEqual(mi[0], 0.0, places=10)
        self.assertGreater(mi[1], 0.68)
        np.testing.assert_allclose(mi, fast_information(samples), atol=2e-6)

    def test_exhaustive_plan_minimizes_three_point_error(self):
        x = np.linspace(0, 1, 9)
        q, h = split_currents(x)
        curves = np.stack([x**2 * 30, np.maximum(0, x - 0.4) * 25])
        plan = plan_two(x, q, h, curves, q[1])

        def err(s):
            ids = sorted(s)
            return np.abs(interpolate(x[ids], curves[:, ids], x[h]) - curves[:, h]).mean()

        self.assertEqual(plan[0], q[1])
        self.assertAlmostEqual(
            err(plan), min(err([q[1], j, k]) for j in q for k in q if len({q[1], j, k}) == 3)
        )

    def test_deployable_next_current(self):
        a = [20, 60, 100, 140, 180, 220]
        targets = [50, 90, 130, 170]
        first = suggest(a, {}, targets, self.control)
        for p in ("eig", "eig-fast", "risk", "horizon", "threshold", "fixed"):
            second = suggest(a, {first: 0}, targets, self.control, policy=p)
            third = suggest(a, {first: 0, second: 10}, targets, self.control, policy=p)
            self.assertTrue({first, second, third}.issubset(a))
            self.assertEqual(len({first, second, third}), 3)
        with self.assertRaises(ValueError):
            suggest(a, {500: 0}, targets, self.control)

    def test_zero_synaptic_conductance_is_base_cell(self):
        cell = np.array([40.0, 6.0, 0.15])
        n = N0 + 250
        noise = np.random.RandomState(721).standard_normal(n)
        base = hh.simulate(
            [*cell, 0.07, 600, 60, 0.1, 70], 721, np.r_[np.zeros(N0), np.full(250, 3.0), 0.0], DT
        )
        np.testing.assert_allclose(
            voltage(cell, np.zeros(n), np.zeros(n), 3.0, noise), base, atol=1e-8
        )

    def test_released_scores_match_report_and_split(self):
        summary = json.loads((DOC / "results.json").read_text())
        for k in summary:
            with np.load(DOC / f"scores-{k}.npz") as z:
                self.assertEqual(len(z["key"]), summary[k]["n"])
                err = np.nanmean(
                    np.abs(z["common"] - z["truth"][None, :, None, None, None, :]), axis=-1
                )
                np.testing.assert_allclose(err, z["common_mae"])
                np.testing.assert_allclose(
                    err[:, :, 0, 2].mean((0, 1)),
                    summary[k]["methods"]["one-step/eig"]["common_mae"],
                )
                for i in range(len(z["key"])):
                    held = z["held"][i]
                    held = held[np.isfinite(held)]
                    self.assertFalse(np.isin(z["choice"][:, i], held).any())


if __name__ == "__main__":
    unittest.main()
