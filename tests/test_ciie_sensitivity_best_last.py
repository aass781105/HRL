"""Sensitivity report checks without executing a scheduling simulation."""

import tempfile
from pathlib import Path
import unittest

from analysis import run_ciie_sensitivity_best_last as evaluation


class CIIEBestLastTests(unittest.TestCase):
    def shared_spec(self):
        return {"model": "CIIE0505", "s": .5, "p": .5, "phase": "best_equals_last",
                "update": 300, "label": "HRL CIIE0505 best=last"}

    def test_cached_cases_are_complete_without_duplicate_0505(self):
        rows = evaluation.cached_results(self.shared_spec())
        self.assertEqual(len(rows), 35)
        self.assertEqual(len({(r["Method_Key"], r["Seed"]) for r in rows}), 35)
        self.assertEqual(sum(r["Model_Name"] == "CIIE0505" for r in rows), 5)
        self.assertFalse(any(r["Model_Name"] == "CIIE0010" for r in rows))

    def test_cross_objectives_use_same_raw_metrics(self):
        for row in evaluation.cached_results(self.shared_spec()):
            self.assertAlmostEqual(row["OBJ"], row["OBJ_S050_P050"])
            self.assertAlmostEqual(row["OBJ_S100_P000"], row["Stability_Cost"])
            self.assertAlmostEqual(row["OBJ_S000_P100"], row["Performance_Cost"])

    def test_cached_only_report_marks_no_0010_model(self):
        rows = evaluation.cached_results(self.shared_spec())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation.report(rows, {}, root)
            table = evaluation.common.read_csv(root / "objective_ratio_best_periodic_mean_std.csv")
            self.assertTrue(all(r["Cases"] == "5" for r in table))
            pure_performance = [r for r in table if r["Stability_Performance_Ratio"] == "0:1"]
            self.assertEqual(len(pure_performance), 2)
            self.assertEqual({r["Method_Key"] for r in pure_performance}, {"slack0", "c01"})


if __name__ == "__main__":
    unittest.main()
