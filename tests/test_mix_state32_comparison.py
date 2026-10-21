"""Cached comparison controls must be read-only and share objective weights."""

import unittest
from unittest.mock import patch

from analysis import run_mix_state32_comparison as evaluation


class State32ComparisonTests(unittest.TestCase):
    def test_objective_recomputed_from_raw_kpis_not_historical_obj(self):
        source = {
            "Scenario": "baseline", "Method_Key": "mch2", "Seed": 1,
            "Makespan": 100.0, "Tardiness": 20.0,
            "Abs_Start_Time_Deviation": 1000.0, "Pair_Flip_Count": 10,
            "Machine_Change_Count": 2, "OBJ": 66.0,
            "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50,
            "Release_Count": 61, "Elapsed_Time_Sec": 1.0,
            "Output_Dir": "unused", "Environment_SHA256": "unused",
        }
        row = evaluation.canonical_row(source, "mch2_300x15", "old.csv", "cached_not_rerun")
        self.assertEqual(row["Performance_Cost"], 60.0)
        self.assertEqual(row["Stability_Cost"], 6.0)
        self.assertEqual(row["OBJ"], 33.0)
        self.assertEqual(row["OBJ_Stability2"], 36.0)
        self.assertEqual(row["OBJ_Stability3"], 39.0)
        self.assertEqual(row["Source_OBJ"], 66.0)

    def test_all_45_cached_controls_are_read_without_simulation(self):
        sources = (evaluation.PREVIOUS / "all_seed_results.csv", evaluation.ORIGINAL / "all_seed_results.csv")
        if not all(path.exists() for path in sources):
            self.skipTest("Historical control CSVs are not installed")
        before = {str(path): evaluation.sha256(path) for path in sources}
        with patch.object(evaluation, "run_new", side_effect=AssertionError("Do not rerun controls")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("Read only")):
            cached = evaluation.load_cached()
        self.assertEqual(len(cached), 45)
        self.assertEqual({row["Method_Key"] for row in cached}, {"previous_min1", "mch2_300x15", "slack0"})
        self.assertTrue(all(row["Result_Source"] == "cached_not_rerun" for row in cached))
        self.assertEqual(before, {str(path): evaluation.sha256(path) for path in sources})
        self.assertTrue(all(row["HOLD_Count"] + row["PPO_Count"] + row["Greedy_Count"] == 160 for row in cached))

    def test_cached_original_action_counts_are_preserved(self):
        if not (evaluation.ORIGINAL / "all_seed_results.csv").exists():
            self.skipTest("Historical control CSV is not installed")
        row = next(r for r in evaluation.load_cached() if r["Method_Key"] == "mch2_300x15"
                   and r["Scenario"] == "baseline" and r["Seed"] == 1)
        self.assertEqual(row["Source_HOLD_Count"], 137)
        self.assertEqual(row["Source_PPO_Count"], 5)
        self.assertEqual(row["HOLD_Count"], 138)
        self.assertEqual(row["PPO_Count"], 4)


if __name__ == "__main__":
    unittest.main()
