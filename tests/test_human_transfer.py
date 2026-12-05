"""Independent checks of the published prediction tables using the standard library."""

import csv
import gzip
import json
import math
import statistics
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from a2.cross_current_data import split


class HumanTransferTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "docs/cross-current/human"

    def test_public_predictions_match_design_and_reported_errors(self):
        with gzip.open(self.root / "forecasts.csv.gz", "rt") as handle:
            rows = list(csv.DictReader(handle))
        report = json.loads((self.root / "results.json").read_text())
        for name in ("one_second", "duration_shift"):
            expected = report[name]
            by_record = defaultdict(list)
            for row in rows:
                if name == "duration_shift" or abs(float(row["duration"]) - 1) <= 0.01:
                    by_record[row["asset"]].append(row)
                    self.assertAlmostEqual(
                        float(row["target"]) * float(row["duration"]),
                        float(row["count"]),
                    )
            self.assertEqual(len(by_record), expected["records"])
            self.assertEqual(len({v[0]["group"] for v in by_record.values()}), expected["groups"])
            all_errors = defaultdict(list)
            points = 0
            for recordings in by_record.values():
                amps = sorted({int(r["amp"]) for r in recordings})
                cal, held = split(len(amps))
                points += len(held)
                anchors = {amps[i] for i in cal}
                self.assertEqual(
                    anchors,
                    {int(r["amp"]) for r in recordings if r["role"] == "anchor"},
                )
                self.assertEqual(len(recordings), 3 * len(amps))
                self.assertEqual({r["seed"] for r in recordings}, {"71", "83", "97"})
                for key in expected["mae"]:
                    errors = [
                        abs(float(r["target"]) - float(r[key]))
                        for r in recordings
                        if r["role"] != "anchor"
                    ]
                    all_errors[key].append(statistics.mean(errors))
            self.assertEqual(points, expected["held"])
            for key, vals in all_errors.items():
                self.assertAlmostEqual(statistics.mean(vals), expected["mae"][key])
            delta = [a - b for a, b in zip(all_errors["donor-guided"], all_errors["counts-only"])]
            contrast = expected["contrasts"]["donor-guided minus counts-only"]
            self.assertAlmostEqual(statistics.mean(delta), contrast["mean"])
            self.assertEqual(sum(d < -1e-9 for d in delta), contrast["wins"])

    def test_subject_interval_against_exhaustive_primary_bootstrap(self):
        with gzip.open(self.root / "forecasts.csv.gz", "rt") as handle:
            errors = defaultdict(list)
            for row in csv.DictReader(handle):
                if float(row["duration"]) == 1 and row["role"] != "anchor":
                    truth = float(row["count"])
                    errors[row["group"], row["asset"]].append(
                        abs(float(row["donor-guided"]) - truth) - abs(float(row["counts-only"]) - truth)
                    )
        groups = defaultdict(list)
        for (group, _), vals in errors.items():
            groups[group].append(statistics.mean(vals))
        self.assertEqual(len(groups), 7)
        totals = np.array([sum(vals) for vals in groups.values()])
        sizes = np.array([len(vals) for vals in groups.values()])
        samples = np.indices((7,) * 7, dtype=np.int8).reshape(7, -1)
        exact = np.quantile(totals[samples].sum(0) / sizes[samples].sum(0), [0.025, 0.975])
        report = json.loads((self.root / "results.json").read_text())["one_second"]
        mc_interval = report["contrasts"]["donor-guided minus counts-only"]["ci95"]
        np.testing.assert_allclose(mc_interval, exact, atol=0.05, rtol=0)

    def test_timing_denominator_includes_silent_candidates(self):
        with gzip.open(self.root / "latencies.csv.gz", "rt") as handle:
            rows = [r for r in csv.DictReader(handle) if float(r["duration"]) == 1]
        report = json.loads((self.root / "results.json").read_text())["one_second"]["latency"]
        for method, stats in report.items():
            matching = [r for r in rows if r["method"] == method]
            responding = [r for r in matching if r["predicted_ms"]]
            self.assertEqual(len(matching), stats["candidates"])
            self.assertEqual(len(responding), stats["responses"])
            self.assertTrue(all(0 <= float(r["predicted_ms"]) < 500 for r in responding))
            self.assertEqual(len({r["asset"] for r in responding}), stats["responding_records"])
            self.assertTrue(math.isfinite(stats["mae_ms"]))


if __name__ == "__main__":
    unittest.main()
