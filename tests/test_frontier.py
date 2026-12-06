import csv
import gzip
import hashlib
import io
import json
import statistics
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from a2.frontier_compare import blend, fit_weights
from a2.frontier_data import DOCS, allen
from a2.cross_current_data import split


def as_csv(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


class FrontierTests(unittest.TestCase):
    def test_unread_outcomes_and_donor_quarantine(self):
        groups = {
            "313862167": "previous",
            "99901": "previous",
            "99902": "primary",
            "99903": "primary",
            "99904": "new",
            "99905": "new",
        }
        cells = [{"specimen_id": k, "donor_id": v} for k, v in groups.items()]
        sweeps = []
        for key in groups:
            for i in range(7):
                value = "blanked-for-testing"
                if i in split(7)[0]:
                    value = "0"
                if i == 6 and key in {"99903", "99904", "99905"}:
                    value = ""
                sweeps.append(
                    {
                        "specimen_id": key,
                        "stimulus_name": "Long Square",
                        "stimulus_duration": "1.0",
                        "stimulus_units": "Amps",
                        "stimulus_absolute_amplitude": str(10 * (i + 1)),
                        "num_spikes": value,
                    }
                )
        tables = {"cell_inventory.csv": as_csv(cells), "sweep_inventory.csv": as_csv(sweeps)}
        with patch(
            "a2.frontier_data.source", side_effect=lambda root, name, url, sha: tables[name]
        ):
            cells, design = allen(Path("."), arms=("complete",), anchor_only=True)
        self.assertEqual([c.key for c in cells], ["99902"])
        self.assertEqual(set(design), {"99902", "99904", "99905"})
        self.assertEqual(design["99904"]["arm"], design["99905"]["arm"])
        c = cells[0]
        self.assertTrue(np.isnan(c.counts[c.held]).all())
        np.testing.assert_array_equal(c.counts[c.cal], 0.0)

    def test_region_specific_stacker(self):
        rows = [
            {
                "truth": [1.0, 3.0],
                "pred": {"a": [1.0, 0.0], "b": [0.0, 3.0]},
                "region": ["interior", "upper"],
            }
        ]
        w = fit_weights(rows, ("a", "b"))
        np.testing.assert_allclose(blend(rows[0]["pred"], rows[0]["region"], w), rows[0]["truth"])


class PublishedFrontierTests(unittest.TestCase):
    def test_frozen_development_comparison(self):
        report = json.loads((DOCS / "development.json").read_text())
        lock = json.loads((DOCS / "lock.json").read_text())
        with gzip.open(DOCS / "development-forecasts.json.gz", "rt") as f:
            rows = json.load(f)
        self.assertEqual(len(rows), report["cells"])
        for key in (lock["candidate"], lock["control"]):
            mae = statistics.mean(
                statistics.mean(abs(p - t) for p, t in zip(r["pred"][key], r["truth"]))
                for r in rows
            )
            self.assertAlmostEqual(mae, report["methods"][key]["mae"], places=12)

    def test_blind_predictions_and_published_counts(self):
        receipt = json.loads((DOCS / "prediction-receipt.json").read_text())
        path = DOCS / "blind-forecasts.json.gz"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), receipt["predictions"])
        self.assertEqual(
            hashlib.sha256((DOCS / "lock.json").read_bytes()).hexdigest(), receipt["lock"]
        )
        with gzip.open(path, "rt") as f:
            preds = json.load(f)
        with gzip.open(DOCS / "blind-outcomes.json.gz", "rt") as f:
            truth = {r["record"]: r for r in json.load(f)}
        score = json.loads((DOCS / "blind-results.json").read_text())
        for arm, stats in score.items():
            rows = [r for r in preds if r["cohort"] == arm]
            self.assertEqual(len(rows), stats["cells"])
            self.assertEqual(sum(len(r["held_pA"]) for r in rows), stats["held"])
            for r in rows:
                self.assertNotIn("truth", r)
                self.assertEqual(r["held_pA"], truth[r["record"]]["held_pA"])
                self.assertTrue(set(r["held_pA"]).isdisjoint(r["amp"][i] for i in r["cal"]))
            for k, m in stats["methods"].items():
                value = statistics.mean(
                    statistics.mean(
                        abs(v - t) for v, t in zip(r["pred"][k], truth[r["record"]]["count"])
                    )
                    for r in rows
                )
                self.assertAlmostEqual(value, m["mae"], places=10)

    def test_parameter_groups_and_mixture_endpoints(self):
        from a2.frontier_design_fit import grouped_views
        from a2.frontier_design_shift import energy, mixture

        train, valid = [v.numpy() for v in grouped_views(20)]
        self.assertEqual(set(train // 4) & set(valid // 4), set())
        np.testing.assert_array_equal(np.sort(np.r_[train, valid]), np.arange(80))
        samples = {"a": np.zeros((5, 128, 2)), "b": np.ones((5, 128, 2))}
        for name in samples:
            weights = {k: float(k == name) for k in samples}
            np.testing.assert_array_equal(mixture(samples, weights, 122), samples[name])
        np.testing.assert_allclose(energy(samples["b"], np.zeros((5, 2))), np.sqrt(2))

    def test_independent_parameter_truth_and_scores(self):
        with (
            np.load(DOCS / "parameter-scores.npz") as first,
            np.load(DOCS / "design-shift-scores.npz") as second,
            np.load(DOCS / "replication-truth.npz") as third,
            np.load(DOCS / "replication-scores.npz") as scores,
        ):
            all_truth = []
            report = json.loads((DOCS / "replication-results.json").read_text())
            for f, result in report.items():
                for data in (first, second, third):
                    all_truth.extend(map(tuple, data[f + "-true"]))
                for name, rec in result["methods"].items():
                    matrix = scores[f + "/" + name + "/energy"]
                    self.assertEqual(matrix.shape, (3, 512))
                    np.testing.assert_allclose(matrix.mean(1), rec["energy_by_seed"])
                    self.assertAlmostEqual(matrix.mean(), rec["energy"], places=12)
                expected = (
                    scores[f + "/diffusion-mixture/energy"] - scores[f + "/control-mixture/energy"]
                )
                self.assertAlmostEqual(
                    expected.mean(), result["diffusion_mixture_minus"]["control-mixture"]["mean"]
                )
            self.assertEqual(len(set(all_truth)), len(all_truth))

    def test_large_confirmation_uses_disjoint_truth_and_prespecified_comparators(self):
        from a2.frontier_replication import CONTROLS, FAMILIES

        files = (
            "parameter-scores.npz",
            "design-shift-scores.npz",
            "replication-truth.npz",
            "precision-truth.npz",
        )
        seen = set()
        for path in files:
            with np.load(DOCS / path) as group:
                for arm in FAMILIES:
                    rows = group[arm + "-true"]
                    ids = set(map(tuple, rows))
                    self.assertEqual(len(rows), len(ids))
                    self.assertTrue(seen.isdisjoint(ids))
                    seen.update(ids)
        self.assertEqual(len(seen), 11008)
        report = json.loads((DOCS / "precision-results.json").read_text())
        with np.load(DOCS / "precision-scores.npz") as s:
            for arm in FAMILIES:
                delta = report[arm]["diffusion_mixture_minus"]
                gates = []
                main = s[arm + "/diffusion-mixture/energy"]
                self.assertEqual(main.shape, (3, 4096))
                for k in CONTROLS:
                    d = main - s[arm + "/" + k + "/energy"]
                    np.testing.assert_allclose(d.mean(1), delta[k]["by_seed"])
                    self.assertAlmostEqual(d.mean(), delta[k]["mean"], places=12)
                    self.assertGreaterEqual(delta[k]["familywise_upper"], delta[k]["ci95"][1])
                    gates.append(delta[k]["familywise_upper"] < 0 and (d.mean(1) < 0).all())
                self.assertEqual(report[arm]["passes_preregistered_comparison"], all(gates))

    def test_retrospective_replay_uses_all_draws_at_archived_currents(self):
        with gzip.open(DOCS / "posterior-transfer-draws.json.gz", "rt") as f:
            rows = json.load(f)
        with gzip.open(DOCS / "blind-outcomes.json.gz", "rt") as f:
            truth = {x["record"]: x for x in json.load(f)}
        results = json.loads((DOCS / "posterior-transfer-results.json").read_text())
        for arm, summary in results.items():
            group = [r for r in rows if r["cohort"] == arm]
            for method, v in summary["methods"].items():
                errors = []
                for r in group:
                    draws = np.array(r["draws"][method])
                    self.assertEqual(draws.shape, (32, len(r["held_pA"])))
                    self.assertEqual(truth[r["record"]]["held_pA"], r["held_pA"])
                    errors.append(abs(np.median(draws, 0) - truth[r["record"]]["count"]).mean())
                self.assertAlmostEqual(np.mean(errors), v["mae"])

    def test_same_calibration_reference_mixture(self):
        from a2.frontier_replication import CONTROLS, FAMILIES

        report = json.loads((DOCS / "reference-mixture-results.json").read_text())
        for seed in (71, 83, 97):
            weights = json.loads((DOCS / f"reference-mixture-{seed}.json").read_text())["weights"]
            self.assertEqual(set(weights), {"ABC", "adjusted-ABC", "MAF", "ConDiSim"})
            self.assertAlmostEqual(sum(weights.values()), 1)
        with (
            np.load(DOCS / "precision-scores.npz") as prior,
            np.load(DOCS / "reference-mixture-scores.npz") as new,
        ):
            for f in FAMILIES:
                rec = report[f]
                self.assertEqual(new[f].shape, (3, 4096))
                self.assertAlmostEqual(new[f].mean(), rec["reference_mixture_energy"])
                diff = prior[f + "/diffusion-mixture/energy"] - new[f]
                np.testing.assert_allclose(
                    diff.mean(1), rec["paired_target_minus"]["ConDiSim-mixture"]["by_seed"]
                )
                intervals = rec["paired_target_minus"]
                self.assertEqual(set(intervals), set(CONTROLS) | {"ConDiSim-mixture"})
                expected = all(
                    v["upper16"] < 0 and max(v["by_seed"]) < 0 for v in intervals.values()
                )
                self.assertEqual(rec["all_eight_pass"], expected)


if __name__ == "__main__":
    unittest.main()
