"""A test-only single-job selector must not alter the min5 training config."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dynamic_lower_methods as fixtures

from analysis.run_greedy_min1_comparison import min1_selection, select_min1


class Min1SelectionTests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)
        self.orch.machine_free_time[:] = [10, 25]
        setting = patch.object(fixtures.h.configs, "greedy_buffer_selection", "min_tail_slack", create=True)
        setting.start()
        self.addCleanup(setting.stop)

    def jobs(self, dues):
        self.orch.buffer = [fixtures.job(100+i, [[1, 0]], due=due, arrival=5)
                            for i, due in enumerate(dues)]
        for job in self.orch.buffer:
            job.meta["total_proc_time"] = 1.0

    def test_actual_release_one_positive_and_restore_min5(self):
        self.jobs([40, 30, 20])
        cls = type(self.orch)
        original = cls.greedy_buffer_candidates
        self.assertEqual(len(self.orch.greedy_buffer_candidates(5)), 3)
        audit = []
        with min1_selection(cls, audit):
            result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [102])
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 101])
        self.assertEqual(audit[0]["Selected_Count"], 1)
        self.assertEqual(audit[0]["Selected_Positive"], 1)
        self.assertEqual(audit[0]["Buffer_Min_Tail_Slack"], 9)
        self.assertEqual(audit[0]["Tail_Reference_Time"], 10)
        self.assertIs(cls.greedy_buffer_candidates, original)
        self.assertEqual(fixtures.h.configs.greedy_buffer_selection, "min_tail_slack")
        self.assertEqual(len(self.orch.greedy_buffer_candidates(5)), 2)

    def test_negative_zero_and_stable_ties(self):
        self.jobs([11, 10, 10, 40])
        self.assertEqual([j.job_id for j in select_min1(self.orch, 5)], [101])
        self.jobs([40, 11])
        self.assertEqual([j.job_id for j in select_min1(self.orch, 5)], [101])

    def test_mask_allows_positive_but_not_empty(self):
        from hl_gate_env import get_hl_action_mask

        self.jobs([40])
        config = SimpleNamespace(hl_action_mode="lower_methods")
        with min1_selection(type(self.orch), []):
            self.assertTrue(get_hl_action_mask(self.orch, 5, config)[2])
            self.orch.buffer = []
            self.assertEqual(select_min1(self.orch, 5), [])
            self.assertFalse(get_hl_action_mask(self.orch, 5, config)[2])

    def test_ppo_still_releases_all_buffer_jobs(self):
        self.jobs([40, 20, 10])
        audit = []
        with min1_selection(type(self.orch), audit):
            result = self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(result["released_job_ids"], [100, 101, 102])
        self.assertEqual(audit, [])

    def test_restore_after_failure(self):
        cls = type(self.orch)
        before = cls.greedy_buffer_candidates, cls.event_release_and_reschedule
        with self.assertRaisesRegex(RuntimeError, "stop"), min1_selection(cls, []):
            raise RuntimeError("stop")
        self.assertEqual((cls.greedy_buffer_candidates, cls.event_release_and_reschedule), before)


if __name__ == "__main__":
    unittest.main()
