import unittest
from unittest.mock import patch

import test_dynamic_lower_methods as fixtures

job = fixtures.job


class TailSlackSelectionTests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)

    def test_greedy_uses_tail_slack_caps_five_and_ignores_ordinary_override(self):
        due_dates = [16, 15, 14, 13, 12, 11, 40, 21]
        jobs = [job(100 + i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate(due_dates)]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        with patch.object(fixtures.h.configs, "greedy_selection_reference", "ordinary", create=True):
            result = self.orch.event_release_and_reschedule(
                5, lower_method="greedy_insertion")
        self.assertEqual(result["released_job_ids"], [105, 104, 103, 102, 101])
        # The sixth negative-slack job, positive-slack job, and zero-slack job
        # remain in the buffer. The threshold is strictly less than zero.
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 106, 107])

    def test_greedy_filter_cannot_be_bypassed_for_terminal_flush(self):
        positive_tail_slack_job = job(92, [[1, 0]], due=40, arrival=5)
        positive_tail_slack_job.meta["total_proc_time"] = 1.0
        self.orch.buffer = [positive_tail_slack_job]
        result = self.orch.event_release_and_reschedule(
            5, lower_method="greedy_insertion", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [])
        self.assertEqual([j.job_id for j in self.orch.buffer], [92])
        self.assertEqual(self.orch._last_full_rows, [
            fixtures.row(17, 0, 0, 0, 10),
            fixtures.row(17, 1, 1, 20, 25),
        ])

    def test_append_selects_positive_and_retains_zero_and_negative(self):
        # Current time is 5 and makespan is 25, so the 75% tail reference is 20.
        self.new.meta["total_proc_time"] = 7
        boundary = job(92, [[1, 0]], due=21.0, arrival=5)
        boundary.meta["total_proc_time"] = 1
        positive = job(93, [[1, 0]], due=22.0, arrival=5)
        positive.meta["total_proc_time"] = 1
        self.orch.buffer = [self.new, boundary, positive]
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(result["released_job_ids"], [93])
        self.assertEqual([j.job_id for j in self.orch.buffer], [91, 92])

    def test_append_starts_at_seventy_five_percent_of_reschedulable_segment(self):
        append_job = job(93, [[3, 0], [0, 4]], due=100, arrival=5)
        self.orch.buffer = [append_job]
        self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(self.orch.last_batch_manifest["machine_free_time_abs"], [10.0, 5.0])
        self.assertEqual(self.orch.last_batch_manifest["append_floor_abs"], 20.0)
        self.assertTrue(self.orch.last_batch_manifest["append_partial_reschedule"])
        rows = [row for row in self.orch.last_batch_rows if row["job"] == 93]
        self.assertEqual(rows[0]["start"], 20.0)

    def test_flush_can_release_ineligible_jobs(self):
        result = self.orch.event_release_and_reschedule(
            5, lower_method="ppo_append", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [91])
        self.assertEqual(self.orch.buffer, [])

    def test_no_match_keeps_buffer(self):
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(result["released_job_ids"], [])
        self.assertEqual([j.job_id for j in self.orch.buffer], [91])
        self.assertEqual(self.orch._last_full_rows, [
            fixtures.row(17, 0, 0, 0, 10),
            fixtures.row(17, 1, 1, 20, 25),
        ])
        self.assertEqual(self.orch.machine_free_time.tolist(), [10.0, 25.0])
        self.assertEqual(self.orch._release_count, 1)
