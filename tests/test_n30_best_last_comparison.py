"""Check the n30 best/last evaluation protocol without running simulations."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from analysis import run_n30_best_last_comparison as evaluation


class N30ComparisonTests(unittest.TestCase):
    def test_cached_controls_remain_read_only(self):
        before = evaluation.sha256(evaluation.SOURCE)
        with patch.object(evaluation, "run_case", side_effect=AssertionError("No simulation")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("No writes")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 45)
        self.assertEqual({r["Method_Key"] for r in rows}, set(evaluation.CONTROLS))
        self.assertEqual(before, evaluation.sha256(evaluation.SOURCE))

    def test_common_objective_and_checkpoint_metadata(self):
        source = {"Scenario": "baseline", "Method_Key": "last", "Seed": 1,
                  "Makespan": 100., "Tardiness": 20., "Abs_Start_Time_Deviation": 1000.,
                  "Pair_Flip_Count": 10, "Machine_Change_Count": 2, "OBJ": 33.,
                  "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50,
                  "Release_Count": 60, "Elapsed_Time_Sec": 1.,
                  "Output_Dir": "unused", "Environment_SHA256": "unused"}
        for method, update in (("last", 200), ("best_val", 180)):
            row = evaluation.canonical_row(source, method, "unused.csv", "test", update)
            self.assertEqual(row["OBJ"], 33.)
            self.assertEqual(row["Stability_Cost"], 6.)
            self.assertEqual(row["Checkpoint_Update"], update)
            self.assertEqual(row["Training_Num_Envs"], 30)
            self.assertEqual(row["Update_Epochs"], 3)

    def test_report_covers_all_paired_cases(self):
        rows = []
        for scenario in evaluation.SCENARIOS:
            for seed in evaluation.SEEDS:
                for method in evaluation.METHODS:
                    row = {key: 1. for key in evaluation.METRICS}
                    row.update(Scenario=scenario, Seed=seed, Method_Key=method, Output_Dir="unused")
                    rows.append(row)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(evaluation, "inspect_run", return_value=([], {}, {}, 0)), \
             patch("builtins.print"):
            evaluation.report(rows, Path(directory))
            self.assertEqual(len(evaluation.read_csv(Path(directory) / "comparison_table.csv")), 20)
            self.assertEqual(len(evaluation.read_csv(Path(directory) / "paired_differences.csv")), 120)
            overview = evaluation.read_csv(Path(directory) / "objective_comparison.csv")
            self.assertEqual(len(overview), 8)
            self.assertTrue(all(float(r["slack0_Change_Pct"]) == 0 for r in overview))


if __name__ == "__main__":
    unittest.main()
