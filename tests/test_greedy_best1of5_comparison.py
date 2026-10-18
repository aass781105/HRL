"""Independent one-job trials must commit only the best MK+TD branch."""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dynamic_lower_methods as fixtures
import greedy_insertion

from analysis.run_greedy_best1of5_comparison import best1of5_selection, select_pool


class Best1Of5Tests(unittest.TestCase):
    def setUp(self):
        fixtures.DynamicLowerMethodsTests.setUp(self)
        self.orch.machine_free_time[:] = [10, 25]

    def jobs(self, dues):
        self.orch.buffer = [fixtures.job(100+i, [[1, 0]], due=due, arrival=5)
                            for i, due in enumerate(dues)]
        for item in self.orch.buffer:
            item.meta["total_proc_time"] = 1.0

    def test_real_five_trials_same_base_no_search_commit_only_one(self):
        self.jobs([40, 20, 30, 50, 60, 70])
        before_rows = copy.deepcopy(self.orch._last_full_rows)
        before_count = self.orch._release_count
        policy = self.orch._ppo
        audit = []
        with patch.object(greedy_insertion, "greedy_insert", wraps=greedy_insertion.greedy_insert) as insert:
            with best1of5_selection(type(self.orch), audit, fixtures.h.configs):
                result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(insert.call_count, 5)
        for call in insert.call_args_list:
            self.assertEqual(call.args[0], before_rows)
            self.assertEqual(len(call.args[2]), 1)
            self.assertEqual(call.kwargs["variant"], "baseline")
            self.assertEqual(call.kwargs["relocation_candidates"], 0)
            self.assertEqual(call.kwargs["relocation_passes"], 0)
        self.assertEqual(self.orch._release_count, before_count+1)
        self.assertIs(self.orch._ppo, policy)
        self.assertEqual(len(result["released_job_ids"]), 1)
        winner = result["released_job_ids"][0]
        self.assertEqual([j.job_id for j in self.orch.buffer], [jid for jid in range(100,106) if jid != winner])
        self.assertEqual({r["job"] for r in self.orch._last_full_rows}, {17, winner})
        self.assertEqual(sum(r["Selected"] for r in audit), 1)
        self.assertEqual(next(r for r in audit if r["Selected"])["Score_MK_Plus_TD"], min(r["Score_MK_Plus_TD"] for r in audit))

    def fake_solver(self, td, observations):
        base_rows = copy.deepcopy(self.orch._last_full_rows)
        base_count = self.orch._release_count
        policy = self.orch._ppo

        def solve(trial, t_e, *args, **kwargs):
            self.assertEqual(trial._last_full_rows, base_rows)
            self.assertEqual(trial._release_count, base_count)
            self.assertIs(trial._ppo, policy)
            chosen = trial.greedy_buffer_candidates(t_e)[0]
            observations.append(chosen.job_id)
            trial._release_count += 1
            trial._last_full_rows.append(fixtures.row(chosen.job_id, 0, 0, 30, 100))
            trial._job_history_finishes[chosen.job_id] = 100
            trial.buffer = [j for j in trial.buffer if j.job_id != chosen.job_id]
            return {"released_job_ids": [chosen.job_id], "sub_tardiness": td.get(chosen.job_id, 0)}
        return solve

    def test_nonfirst_candidate_can_win_and_losers_do_not_leak(self):
        self.jobs([40, 20, 30])
        seen, audit = [], []
        with patch.object(type(self.orch), "event_release_and_reschedule",
                          self.fake_solver({101: 30, 102: 0, 100: 50}, seen)):
            with best1of5_selection(type(self.orch), audit, fixtures.h.configs):
                result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(seen, [101, 102, 100])
        self.assertEqual(result["released_job_ids"], [102])
        self.assertEqual(self.orch._job_history_finishes, {102: 100})
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 101])
        self.assertEqual(next(r for r in audit if r["Selected"])["Candidate_Rank"], 2)

    def test_equal_scores_keep_tail_slack_order(self):
        self.jobs([40, 20, 30])
        seen, audit = [], []
        with patch.object(type(self.orch), "event_release_and_reschedule", self.fake_solver({}, seen)):
            with best1of5_selection(type(self.orch), audit, fixtures.h.configs):
                result = self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(result["released_job_ids"], [101])
        self.assertEqual(len(audit), 3)

    def test_failure_does_not_change_real_schedule_or_buffer(self):
        self.jobs([40, 20])
        before_rows = copy.deepcopy(self.orch._last_full_rows)
        before_count = self.orch._release_count
        original = type(self.orch).greedy_buffer_candidates

        def fail(trial, *args, **kwargs):
            trial.buffer.clear()
            trial._last_full_rows.clear()
            trial._release_count += 1
            raise RuntimeError("failed trial")
        with patch.object(type(self.orch), "event_release_and_reschedule", fail):
            with self.assertRaisesRegex(RuntimeError, "failed trial"), best1of5_selection(type(self.orch), [], fixtures.h.configs):
                self.orch.event_release_and_reschedule(5, lower_method="greedy_insertion")
        self.assertEqual(self.orch._last_full_rows, before_rows)
        self.assertEqual(self.orch._release_count, before_count)
        self.assertEqual([j.job_id for j in self.orch.buffer], [100, 101])
        self.assertIs(type(self.orch).greedy_buffer_candidates, original)

    def test_empty_mask_and_ppo_are_unchanged(self):
        from hl_gate_env import get_hl_action_mask

        audit = []
        with best1of5_selection(type(self.orch), audit, fixtures.h.configs):
            self.orch.buffer = []
            self.assertEqual(select_pool(self.orch, 5), [])
            self.assertFalse(get_hl_action_mask(self.orch, 5, SimpleNamespace(hl_action_mode="lower_methods"))[2])
            self.jobs([40, 30])
            result = self.orch.event_release_and_reschedule(5, lower_method="ppo_reschedule")
        self.assertEqual(result["released_job_ids"], [100, 101])
        self.assertEqual(audit, [])


if __name__ == "__main__":
    unittest.main()
