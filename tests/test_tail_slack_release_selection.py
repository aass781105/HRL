import unittest

import test_dynamic_lower_methods as fixtures

job = fixtures.job


class TailSlackSelectionTests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)

    def test_greedy_selects_five_smallest_and_retains_rest(self):
        jobs = [job(100 + i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([16, 15, 14, 13, 12, 11, 40])]
        self.orch.buffer = jobs
        result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(result["released_job_ids"], [105, 104, 103, 102, 101])
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 106])

    def test_append_includes_zero_and_retains_negative(self):
        # Current makespan is 25, so the shared tail reference is 18.75.
        self.new.meta["total_proc_time"] = 7
        boundary = job(92, [[1, 0]], due=19.75, arrival=5)
        boundary.meta["total_proc_time"] = 1
        self.orch.buffer = [self.new, boundary]
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(result["released_job_ids"], [92])
        self.assertEqual([j.job_id for j in self.orch.buffer], [91])

    def test_append_starts_at_seventy_five_percent_of_current_makespan(self):
        append_job = job(93, [[3, 0], [0, 4]], due=100, arrival=5)
        self.orch.buffer = [append_job]
        self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(self.orch.last_batch_manifest["machine_free_time_abs"], [10.0, 5.0])
        self.assertEqual(self.orch.last_batch_manifest["append_floor_abs"], 18.75)
        self.assertTrue(self.orch.last_batch_manifest["append_partial_reschedule"])
        rows = [row for row in self.orch.last_batch_rows if row["job"] == 93]
        self.assertEqual(rows[0]["start"], 18.75)

    def test_flush_can_release_ineligible_jobs(self):
        result = self.orch.event_release_and_reschedule(
            5, lower_method="ppo_append", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [91])
        self.assertEqual(self.orch.buffer, [])

    def test_no_match_keeps_buffer(self):
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_append")
        self.assertEqual(result["released_job_ids"], [])
        self.assertEqual([j.job_id for j in self.orch.buffer], [91])
