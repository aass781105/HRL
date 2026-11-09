"""OP1 evaluation must preserve cached controls and common objective weights."""

import subprocess
import unittest
from unittest.mock import patch

from analysis import run_mix_state33_comparison as evaluation


class State33ComparisonTests(unittest.TestCase):
    def test_objective_and_training_labels(self):
        source = {
            "Scenario": "baseline", "Method_Key": "state33", "Seed": 1, "Makespan": 100,
            "Tardiness": 20, "Abs_Start_Time_Deviation": 1000,
            "Pair_Flip_Count": 10, "Machine_Change_Count": 2, "OBJ": 999,
            "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50,
            "Release_Count": 60, "Elapsed_Time_Sec": 1,
            "Output_Dir": "unused", "Environment_SHA256": "unused",
        }
        row = evaluation.canonical_row(source, "state33", "new.csv", "new_simulation")
        self.assertEqual(row["OBJ"], 33)
        self.assertEqual(row["Stability_Cost"], 6)
        self.assertEqual(row["Training_Updates"], 200)
        self.assertEqual(row["Manual_State_Dim"], 33)
        self.assertEqual(row["Source_OBJ"], 999)

    def test_cached_controls_read_only(self):
        path = evaluation.SOURCE / "all_seed_results.csv"
        if not path.exists():
            self.skipTest("Historical results unavailable")
        before = evaluation.sha256(path)
        with patch.object(evaluation, "run_new", side_effect=AssertionError("No reruns")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("Read only")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 45)
        self.assertEqual({r["Method_Key"] for r in rows}, {"state32", "mch2_300x15", "slack0"})
        self.assertEqual(evaluation.sha256(path), before)

    def test_probe_does_not_change_default_solver(self):
        # Pin the pre-OP1 reference; HEAD already includes the historical probe.
        reference = subprocess.run(
            ["rtk", "proxy", "git", "show", "8073f7a^:greedy_insertion.py"],
            cwd=evaluation.ROOT, capture_output=True, check=True,
        ).stdout
        current = (evaluation.ROOT / "greedy_insertion.py").read_bytes()
        self.assertTrue(evaluation.greedy_compatibility(reference, current))
        with self.assertRaises(ValueError):
            evaluation.greedy_compatibility(reference, current + b"\nchanged_solver = True\n")

    def test_decimal_buffer_count_in_native_csv(self):
        raw = {"Raw_Candidate_OP1_Slack": "-5.000000",
               "Raw_Buf_Min_Slack": "10.000000", "Raw_Buffer_Count": "1.000000"}
        with patch.object(evaluation.previous, "verify_arrival_states"), \
             patch.object(evaluation, "unique_file", side_effect=lambda output, suffix: suffix), \
             patch.object(evaluation, "read_csv", side_effect=[
                 [{"Event_ID": str(i), **raw} for i in range(160)],
                 [{"Event_ID": str(i), "Norm_Candidate_OP1_Slack": "-0.100000"} for i in range(160)],
             ]), \
             patch.object(evaluation, "inspect_run", return_value=(
                 [{"Candidate_OP1_Slack": "-5.000000"}] * 160, {}, {}, 0)):
            evaluation.verify_state_csv("unused")


if __name__ == "__main__":
    unittest.main()
