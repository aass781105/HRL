"""Checks for the state34 test protocol without launching formal simulations."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import run_state34_tail5_comparison as evaluation


def make_orch(margins):
    jobs = [SimpleNamespace(job_id=i, meta={"due_date": 22. + margin, "total_proc_time": 2.},
                            operations=[]) for i, margin in enumerate(margins)]
    return SimpleNamespace(buffer=jobs, machine_free_time=[20., 100.])


class State34ComparisonTests(unittest.TestCase):
    def test_tail_admission_strict_cutoff_cap_and_stable_ties(self):
        orch = make_orch([0., -1., -2., -3., -4., -5., -5., 10.])
        reference, ranked, selected = evaluation.tail_candidates(orch, 10.)
        self.assertEqual(reference, 20.)
        self.assertEqual(len(ranked), 8)
        self.assertEqual([jid for _, jid in selected], [5, 6, 4, 3, 2])
        self.assertTrue(all(slack < 0. for slack, _ in selected))

    def test_idle_machine_reference_and_empty_buffer(self):
        orch = make_orch([0.])
        orch.machine_free_time = [0., 100.]
        self.assertEqual(evaluation.tail_candidates(orch, 10.)[0], 10.)
        self.assertEqual(evaluation.tail_candidates(orch, 10.)[2], [])
        orch.buffer = []
        orch.machine_free_time = [float("nan"), float("inf")]
        self.assertEqual(evaluation.tail_candidates(orch, 10.), (10., [], []))

    def test_canonical_objective_and_new_state_labels(self):
        source = {
            "Scenario": "baseline", "Method_Key": "tail5_last", "Seed": 1,
            "Makespan": 100., "Tardiness": 20., "Abs_Start_Time_Deviation": 1000.,
            "Pair_Flip_Count": 10, "Machine_Change_Count": 2, "OBJ": 999.,
            "HOLD_Count": 100, "PPO_Count": 10, "Greedy_Count": 50, "Release_Count": 60,
            "Elapsed_Time_Sec": 1., "Output_Dir": "unused", "Environment_SHA256": "unused",
        }
        result = evaluation.canonical_row(source, "tail5_last", "unused.csv", "new_simulation", 200)
        self.assertEqual(result["OBJ"], 33.)
        self.assertEqual(result["Stability_Cost"], 6.)
        self.assertEqual(result["Manual_State_Dim"], 34)
        self.assertEqual(result["Greedy_Max_Orders_Per_Release"], 5)
        self.assertEqual(result["Checkpoint_Update"], 200)
        self.assertEqual(result["Source_OBJ"], 999.)

    def test_cached_controls_read_only_and_complete(self):
        if not evaluation.SOURCE.exists():
            self.skipTest("Historical controls unavailable")
        before = evaluation.sha256(evaluation.SOURCE)
        with patch.object(evaluation, "run_case", side_effect=AssertionError("No reruns")), \
             patch.object(evaluation, "write_csv", side_effect=AssertionError("Read only")):
            rows = evaluation.load_cached()
        self.assertEqual(len(rows), 75)
        self.assertEqual(len({(r["Method_Key"], r["Scenario"], r["Seed"]) for r in rows}), 75)
        self.assertEqual(evaluation.sha256(evaluation.SOURCE), before)
        self.assertTrue(all(r["Result_Source"] == "cached_not_rerun" for r in rows))

    def test_report_reuses_established_implementation_without_persistent_global_changes(self):
        methods = evaluation.prior.METHODS
        with patch.object(evaluation.prior, "report") as report:
            evaluation.report([], Path("unused"))
            report.assert_called_once_with([], Path("unused"))
        self.assertIs(evaluation.prior.METHODS, methods)


if __name__ == "__main__":
    unittest.main()
