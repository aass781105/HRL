import unittest
from types import SimpleNamespace
from unittest.mock import patch

from analysis import run_state32_counterfactual as cf


class CounterfactualTests(unittest.TestCase):
    def test_finishes_include_executed_and_current_rows_without_duplicates(self):
        orch = SimpleNamespace(_job_history_finishes={1: 5.},
                               _global_rows=[{"job": 1, "end": 10}, {"job": 2, "end": 20}],
                               _last_full_rows=[{"job": 2, "end": 20}, {"job": 3, "end": 30}])
        result = cf.finishes(orch)
        self.assertEqual(result, {1: 10., 2: 20., 3: 30.})
        self.assertEqual(cf.td_by_job(result, {1: {"due_date": 12}, 2: {"due_date": 18}, 3: {"due_date": 10}}),
                         {1: 0., 2: 2., 3: 20.})

    def test_same_prefix_rejects_changes_but_ignores_runtime(self):
        a = [{"Event_ID": str(i), "Action_Requested": "0", "Solve_Time_Sec": "1"} for i in range(1, 161)]
        b = [{**r, "Solve_Time_Sec": "2"} for r in a]
        cf.compare_steps(a, b, 160)
        b[84] = {**b[84], "Action_Requested": "1"}
        cf.compare_steps(a, b, 84)
        with self.assertRaisesRegex(ValueError, "event 85"):
            cf.compare_steps(a, b, 85)

    def test_snapshot_digest_is_order_independent_but_detects_state_changes(self):
        self.assertEqual(cf.digest({"a": 1, "b": [2, 3]}), cf.digest({"b": [2, 3], "a": 1}))
        self.assertNotEqual(cf.digest({"a": 1}), cf.digest({"a": 2}))

    def test_objective_uses_same_comparison_weights(self):
        result = cf.final_metrics(100, {"total_tardiness": 20, "abs_start_time_deviation": 1000,
                                       "pair_flip_count": 10, "machine_change_count": 2,
                                       "objective": 33})
        self.assertEqual(result["SC"], 6)
        self.assertEqual(result["OBJ"], 33)

    def test_no_terminal_target_that_would_override_hold(self):
        self.assertTrue(all(1 < event < 160 for _, _, event in cf.CASES.values()))
        self.assertEqual(len(cf.CASES), 6)

    def test_intervention_label_does_not_trigger_cadence_parser(self):
        import inspect
        self.assertNotIn('inspect_run(output, 160, "counterfactual")', inspect.getsource(cf.finalize_branch))
        self.assertIn('inspect_run(output, 160, "intervention")', inspect.getsource(cf.finalize_branch))


if __name__ == "__main__":
    unittest.main()
