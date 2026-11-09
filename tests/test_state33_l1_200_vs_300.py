"""The paired update-budget evaluation must not rerun cached rule controls."""

import unittest
from unittest.mock import patch

import yaml

from analysis import run_state33_l1_200_vs_300 as evaluation


class PairedUpdateBudgetTests(unittest.TestCase):
    def test_configs_differ_only_by_budget_and_output(self):
        values = {method: yaml.safe_load(path.read_text(encoding="utf-8-sig"))
                  for method, path in evaluation.CONFIGS.items()}
        evaluation.validate_configs(values)
        values["u200"]["hl_ppo_gae_lambda"] = .98
        with self.assertRaises(ValueError):
            evaluation.validate_configs(values)

    def test_cached_controls_are_read_only(self):
        path = evaluation.SOURCE / "all_seed_results.csv"
        if not path.exists():
            self.skipTest("Historical results are not installed")
        before = evaluation.sha256(path)
        with patch.object(evaluation, "run_new", side_effect=AssertionError("No simulation")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("No write")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 15)
        self.assertEqual({r["Method_Key"] for r in rows}, {"slack0"})
        self.assertEqual(before, evaluation.sha256(path))

    def test_common_objective_and_correct_budget_labels(self):
        source = {
            "Scenario": "baseline", "Method_Key": "u300", "Seed": 1,
            "Makespan": 100., "Tardiness": 20., "Abs_Start_Time_Deviation": 1000.,
            "Pair_Flip_Count": 10, "Machine_Change_Count": 2, "OBJ": 999.,
            "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50,
            "Release_Count": 60, "Elapsed_Time_Sec": 1.,
            "Output_Dir": "unused", "Environment_SHA256": "unused",
        }
        for method, updates in (("u200", 200), ("u300", 300)):
            row = evaluation.canonical_row(source, method, "new.csv", "new_simulation")
            self.assertEqual(row["OBJ"], 33.)
            self.assertEqual(row["Stability_Cost"], 6.)
            self.assertEqual(row["Training_Updates"], updates)
            self.assertEqual(row["Manual_State_Dim"], 33)


if __name__ == "__main__":
    unittest.main()
