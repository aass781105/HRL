import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_dynamic_lower_methods as fixtures

job = fixtures.job


class TailSlackSelectionTests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)
        selection_patch = patch.object(
            fixtures.h.configs, "greedy_buffer_selection", "negative_tail_slack", create=True)
        selection_patch.start()
        self.addCleanup(selection_patch.stop)
        limit_patch = patch.object(fixtures.h.configs, "greedy_max_orders_per_release", 5, create=True)
        limit_patch.start()
        self.addCleanup(limit_patch.stop)

    def test_min_slack_uses_current_time_without_tail_reference_or_cutoff(self):
        jobs = [job(100+i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([40, 20, 20])]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        self.orch.machine_free_time[:] = [1000.0, 2000.0]
        with patch.multiple(fixtures.h.configs, greedy_buffer_selection="min_slack",
                            greedy_max_orders_per_release=1), \
             patch.object(self.orch, "tail_slack_reference_time", side_effect=AssertionError), \
             patch("model.hl_gate_state.compute_buffer_slack_stats",
                   wraps=fixtures.compute_buffer_slack_stats) as compute:
            chosen = self.orch.greedy_buffer_candidates(5)
        self.assertEqual([item.job_id for item in chosen], [101])
        self.assertTrue(all(call.kwargs["reference_time"] == 5.0 for call in compute.call_args_list))

    def test_min_slack_accounts_for_work_not_only_due_date(self):
        first = job(100, [[1, 0]], due=20, arrival=5)
        second = job(101, [[15, 0]], due=30, arrival=5)
        first.meta["total_proc_time"], second.meta["total_proc_time"] = 1.0, 15.0
        self.orch.buffer = [first, second]
        with patch.multiple(fixtures.h.configs, greedy_buffer_selection="min_slack",
                            greedy_max_orders_per_release=1):
            self.assertEqual([j.job_id for j in self.orch.greedy_buffer_candidates(5)], [101])

    def test_default_min_slack_masks_only_empty_buffer(self):
        from hl_gate_env import get_hl_action_mask

        self.new.meta.update(total_proc_time=7.0, due_date=100.0)
        with patch.object(fixtures.h.configs, "greedy_buffer_selection", "min_slack"):
            config = SimpleNamespace(hl_action_mode="lower_methods")
            self.assertTrue(get_hl_action_mask(self.orch, 5, config)[2])
            self.orch.buffer = []
            self.assertFalse(get_hl_action_mask(self.orch, 5, config)[2])

    def test_configured_minimum_one_releases_positive_job_and_keeps_others(self):
        jobs = [job(100+i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([40, 20, 20])]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        self.orch.machine_free_time[:] = [10.0, 25.0]
        with patch.multiple(fixtures.h.configs, greedy_buffer_selection="min_tail_slack",
                            greedy_max_orders_per_release=1):
            result = self.orch.event_release_and_reschedule(
                5, lower_method="greedy_insertion", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [101])
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 102])

    def test_configured_limit_one_retains_negative_filter_when_requested(self):
        self.orch.buffer = [job(100+i, [[1, 0]], due=due, arrival=5)
                            for i, due in enumerate([40, 6, 7])]
        for item in self.orch.buffer:
            item.meta["total_proc_time"] = 1.0
        self.orch.machine_free_time[:] = [10.0, 25.0]
        with patch.object(fixtures.h.configs, "greedy_max_orders_per_release", 1):
            self.assertEqual([j.job_id for j in self.orch.greedy_buffer_candidates(5)], [101])
            self.orch.buffer = self.orch.buffer[:1]
            self.assertEqual(self.orch.greedy_buffer_candidates(5), [])

    def test_invalid_greedy_release_limits_are_rejected(self):
        for limit in (0, -1, 6, 1.5, True):
            with self.subTest(limit=limit), patch.object(
                    fixtures.h.configs, "greedy_max_orders_per_release", limit):
                with self.assertRaisesRegex(ValueError, "greedy_max_orders_per_release"):
                    self.orch.greedy_buffer_candidates(5)

    def test_greedy_limit_one_does_not_limit_ppo_release(self):
        jobs = [job(100+i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([40, 20, 10])]
        self.orch.buffer = jobs
        with patch.object(fixtures.h.configs, "greedy_max_orders_per_release", 1):
            result = self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(result["released_job_ids"], [100, 101, 102])

    def test_min_tail_slack_releases_five_including_zero_positive_and_stable_ties(self):
        jobs = [job(100 + i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([15, 10, 11, 12, 12, 40, 13])]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        self.orch.machine_free_time[:] = [10.0, 25.0]
        with patch.object(fixtures.h.configs, "greedy_buffer_selection", "min_tail_slack"):
            result = self.orch.event_release_and_reschedule(
                5, lower_method="greedy_insertion", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [101, 102, 103, 104, 106])
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 105])

    def test_min_tail_slack_fewer_than_five_and_empty_buffer(self):
        jobs = [job(100 + i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate([40, 20])]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        self.orch.machine_free_time[:] = [10.0, 25.0]
        with patch.object(fixtures.h.configs, "greedy_buffer_selection", "min_tail_slack"):
            self.assertEqual([j.job_id for j in self.orch.greedy_buffer_candidates(5)], [101, 100])
            self.orch.buffer = []
            self.assertEqual(self.orch.greedy_buffer_candidates(5), [])

    def test_action_mask_uses_same_selection_rule(self):
        from hl_gate_env import get_hl_action_mask

        self.new.meta["total_proc_time"] = 7.0
        self.new.meta["due_date"] = 100.0
        self.orch.machine_free_time[:] = [10.0, 25.0]
        config = SimpleNamespace(hl_action_mode="lower_methods")
        self.assertFalse(get_hl_action_mask(self.orch, 5, config)[2])
        with patch.object(fixtures.h.configs, "greedy_buffer_selection", "min_tail_slack"):
            self.assertTrue(get_hl_action_mask(self.orch, 5, config)[2])
            self.orch.buffer = []
            self.assertFalse(get_hl_action_mask(self.orch, 5, config)[2])

    def test_unknown_selection_is_rejected(self):
        with patch.object(fixtures.h.configs, "greedy_buffer_selection", "invalid"):
            with self.assertRaisesRegex(ValueError, "greedy_buffer_selection"):
                self.orch.greedy_buffer_candidates(5)

    def test_greedy_uses_tail_slack_caps_five_and_ignores_ordinary_override(self):
        due_dates = [6, 7, 8, 9, 10, 11, 40, 21]
        jobs = [job(100 + i, [[1, 0]], due=due, arrival=5)
                for i, due in enumerate(due_dates)]
        for item in jobs:
            item.meta["total_proc_time"] = 1.0
        self.orch.buffer = jobs
        self.orch.machine_free_time[:] = [10.0, 25.0]
        with patch.object(fixtures.h.configs, "greedy_selection_reference", "ordinary", create=True):
            result = self.orch.event_release_and_reschedule(
                5, lower_method="greedy_insertion")
        self.assertEqual(result["released_job_ids"], [100, 101, 102, 103, 104])
        # The sixth negative-slack job, positive-slack job, and zero-slack job
        # remain in the buffer. Slack is measured from min(machine_free_time).
        self.assertEqual([j.job_id for j in self.orch.buffer], [105, 106, 107])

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

    def test_ppo_releases_positive_zero_and_negative_slack_jobs(self):
        self.orch.machine_free_time[:] = [10.0, 25.0]
        self.new.meta["total_proc_time"] = 7
        boundary = job(92, [[1, 0]], due=11.0, arrival=5)
        boundary.meta["total_proc_time"] = 1
        positive = job(93, [[1, 0]], due=12.0, arrival=5)
        positive.meta["total_proc_time"] = 1
        self.orch.buffer = [self.new, boundary, positive]
        result = self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(result["released_job_ids"], [91, 92, 93])
        self.assertEqual(self.orch.buffer, [])

    def test_tail_slack_reference_is_earliest_machine_free_time(self):
        self.orch.machine_free_time[:] = [14.0, 27.0]
        self.assertEqual(self.orch.tail_slack_reference_time(5), 14.0)

    def test_flush_can_release_ineligible_jobs(self):
        result = self.orch.event_release_and_reschedule(
            5, lower_method="ppo_reschedule", select_buffer=False)
        self.assertEqual(result["released_job_ids"], [91])
        self.assertEqual(self.orch.buffer, [])

    def test_no_greedy_match_keeps_buffer(self):
        self.new.meta["total_proc_time"] = 7.0
        self.new.meta["due_date"] = 100.0
        self.orch.machine_free_time[:] = [10.0, 25.0]
        result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(result["released_job_ids"], [])
        self.assertEqual([j.job_id for j in self.orch.buffer], [91])
        self.assertEqual(self.orch._last_full_rows, [
            fixtures.row(17, 0, 0, 0, 10),
            fixtures.row(17, 1, 1, 20, 25),
        ])
        self.assertEqual(self.orch.machine_free_time.tolist(), [10.0, 25.0])
        self.assertEqual(self.orch._release_count, 1)
