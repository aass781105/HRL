"""Keep old controls read-only and use a common objective for the ep20 test."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis import run_state33_ep20_comparison as evaluation


class Ep20ComparisonTests(unittest.TestCase):
    def test_cached_controls_are_not_simulated_or_written(self):
        source = evaluation.SOURCE / "all_seed_results.csv"
        before = evaluation.sha256(source)
        with patch.object(evaluation, "run_new", side_effect=AssertionError("No simulation")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("No writes")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 45)
        self.assertEqual({row["Method_Key"] for row in rows}, {"old200", "old300", "slack0"})
        self.assertEqual(before, evaluation.sha256(source))

    def test_common_objective_and_training_metadata(self):
        source = {
            "Scenario": "baseline", "Method_Key": "ep20", "Seed": 1,
            "Makespan": 100., "Tardiness": 20., "Abs_Start_Time_Deviation": 1000.,
            "Pair_Flip_Count": 10, "Machine_Change_Count": 2, "OBJ": 33.,
            "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50,
            "Release_Count": 60, "Elapsed_Time_Sec": 1.,
            "Output_Dir": "unused", "Environment_SHA256": "unused",
        }
        for key, epochs, episodes in (("ep20", 4, 20), ("old200", 3, 10), ("old300", 3, 10)):
            row = evaluation.canonical_row(source, key, "unused.csv", "test")
            self.assertEqual(row["OBJ"], 33.)
            self.assertEqual(row["Stability_Cost"], 6.)
            self.assertEqual(row["Update_Epochs"], epochs)
            self.assertEqual(row["Instance_Episodes"], episodes)

    def test_params_compatibility_only_removes_validation_arguments(self):
        base = b"# Existing settings\r\nparser.parse_args()\r\n"
        additions = b"".join(
            f"parser.add_argument('--hl_ppo_validation_{name}', default=None)\r\n".encode()
            for name in ("scenarios", "seeds", "greedy_candidates", "greedy_passes"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "params.py"
            path.write_bytes(base + additions)
            self.assertEqual(evaluation.compatible_params_hash(path), hashlib.sha256(base).hexdigest())
            path.write_bytes(base + additions + b"other_change = True\r\n")
            self.assertNotEqual(evaluation.compatible_params_hash(path), hashlib.sha256(base).hexdigest())


if __name__ == "__main__":
    unittest.main()
