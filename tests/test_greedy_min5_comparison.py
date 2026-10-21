"""Test-only selector must change admission, not the lower search algorithm."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dynamic_lower_methods as fixtures

from analysis.run_greedy_min5_comparison import min5_selection, ranked_buffer, select_min5


class Min5SelectionTests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)
        # This historical comparison explicitly starts with the old cutoff.
        selection = patch.object(fixtures.h.configs, "greedy_buffer_selection", "negative_tail_slack")
        selection.start()
        self.addCleanup(selection.stop)
        self.orch.machine_free_time[:] = [10, 25]

    def jobs(self, dues):
        jobs = [fixtures.job(100+i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate(dues)]
        for job in jobs:
            job.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        return jobs

    def test_smallest_five_include_zero_and_positive_keep_stable_ties(self):
        self.jobs([15, 10, 11, 12, 12, 40, 13])
        self.assertEqual([j.job_id for j in select_min5(self.orch, 5)], [101, 102, 103, 104, 106])
        self.assertEqual([slack for slack, _ in ranked_buffer(self.orch, 5)], [-1, 0, 1, 1, 2, 4, 29])

    def test_fewer_than_five_and_empty(self):
        jobs = self.jobs([40, 30])
        self.assertEqual(select_min5(self.orch, 5), jobs[::-1])
        self.orch.buffer = []
        self.assertEqual(select_min5(self.orch, 5), [])

    def test_release_and_availability_change_together_then_restore(self):
        self.jobs([40, 30, 20, 50, 60, 70])
        audit = []
        cls = type(self.orch)
        original = cls.greedy_buffer_candidates
        self.assertEqual(self.orch.greedy_buffer_candidates(5), [])
        with min5_selection(cls, audit):
            self.assertEqual(len(self.orch.greedy_buffer_candidates(5)), 5)
            result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertIs(cls.greedy_buffer_candidates, original)
        self.assertEqual(result["released_job_ids"], [102, 101, 100, 103, 104])
        self.assertEqual([j.job_id for j in self.orch.buffer], [105])
        self.assertEqual(audit[0]["Selected_Positive"], 5)
        self.assertEqual(audit[0]["Tail_Reference_Time"], 10)

    def test_override_is_restored_after_exception(self):
        cls = type(self.orch)
        original = cls.greedy_buffer_candidates
        with self.assertRaisesRegex(RuntimeError, "stop"), min5_selection(cls, []):
            raise RuntimeError("stop")
        self.assertIs(cls.greedy_buffer_candidates, original)

    def test_nonfinite_slack_rejected(self):
        self.jobs([20])
        with patch("model.hl_gate_state.compute_buffer_slack_stats", return_value={"avg_slack": float("nan")}):
            with self.assertRaisesRegex(ValueError, "finite"):
                select_min5(self.orch, 5)


if __name__ == "__main__":
    unittest.main()
