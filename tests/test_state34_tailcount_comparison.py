"""Read-only protocol and count-state checks; no formal simulations."""

import math
from pathlib import Path
import unittest
from unittest.mock import patch

from analysis import run_state34_tailcount_comparison as evaluation


def observation(count, total, size=10):
    raw = {"Raw_Buffer_Tail_NegSlack_Count": str(count), "Raw_Buffer_Count": str(size),
           "Raw_Buffer_Tail_NegSlack_Sum": str(total), "Raw_Tail_Slack_Reference_Time": "20"}
    policy = {"Log_Buffer_Tail_NegSlack_Count": str(math.log1p(count)),
              "Norm_Buffer_Tail_NegSlack_Sum": str(total / 50.)}
    step = {"Buffer_Tail_NegSlack_Count": str(count), "Buffer_Tail_NegSlack_Sum": str(total),
            "Tail_Slack_Reference_Time": "20", "Greedy_Available": str(int(count > 0)),
            "Action_Requested": "2" if count else "0"}
    return raw, policy, step


class TailCountComparisonTests(unittest.TestCase):
    def test_zero_and_beyond_five_count(self):
        for count, total in [(0, 0.), (1, 2.), (7, 28.)]:
            evaluation.validate_tail_observation(*observation(count, total))

    def test_ratio_instead_of_log_count_rejected(self):
        raw, policy, step = observation(7, 28.)
        policy["Log_Buffer_Tail_NegSlack_Count"] = "0.7"
        with self.assertRaisesRegex(ValueError, "feature mismatch"):
            evaluation.validate_tail_observation(raw, policy, step)

    def test_wrong_count_or_mask_rejected(self):
        raw, policy, step = observation(7, 28.)
        step["Greedy_Available"] = "0"
        with self.assertRaisesRegex(ValueError, "mask"):
            evaluation.validate_tail_observation(raw, policy, step)
        raw, policy, step = observation(7, 28., size=5)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            evaluation.validate_tail_observation(raw, policy, step)

    def test_cached_controls_are_complete_and_read_only(self):
        before = evaluation.sha256(evaluation.SOURCE)
        with patch.object(evaluation, "run_case", side_effect=AssertionError("No reruns")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("Read only")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 75)
        self.assertEqual(len({(r["Method_Key"], r["Scenario"], r["Seed"]) for r in rows}), 75)
        self.assertEqual(evaluation.sha256(evaluation.SOURCE), before)
        self.assertTrue(all(r["Result_Source"] == "cached_not_rerun" for r in rows))
        self.assertEqual(set(r["Method_Key"] for r in rows), set(evaluation.CACHED_MAP.values()))

    def test_canonical_new_checkpoint_and_objective(self):
        source = evaluation.load_cached()[0]
        row = evaluation.canonical_row(source, evaluation.METHOD, "new.csv", "new_simulation")
        self.assertEqual(row["Checkpoint_Update"], 300)
        self.assertEqual(row["Training_Num_Envs"], 21)
        self.assertEqual(row["Manual_State_Schema"], evaluation.SCHEMA)
        self.assertEqual(row["Greedy_Max_Orders_Per_Release"], 5)
        self.assertAlmostEqual(row["OBJ"], source["OBJ"])

    def test_report_restores_existing_method_registry(self):
        original = evaluation.reports.METHODS
        with patch.object(evaluation.reports, "report") as report, \
             patch.object(evaluation, "write_csv") as write:
            rows = evaluation.load_cached()
            prototype = [r for r in rows if r["Method_Key"] == "tailratio_best"]
            for method in evaluation.METHODS:
                if not any(r["Method_Key"] == method for r in rows):
                    rows.extend({**r, "Method_Key": method} for r in prototype)
            evaluation.report(rows, Path("unused"))
        self.assertIs(evaluation.reports.METHODS, original)
        report.assert_called_once()
        self.assertEqual(len(write.call_args.args[1]), 30)


if __name__ == "__main__":
    unittest.main()
