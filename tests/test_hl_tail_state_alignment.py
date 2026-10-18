"""Observation tail slack uses mean tails; Greedy selection keeps earliest tails."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "argv", [sys.argv[0]]):
    import hl_gate_env as training
    import hrl_main as evaluation
    from hrl_orchestrator import GlobalTimelineOrchestrator, JobSpec, OperationSpec
    from model.hl_gate_state import compute_wip_machine_tail_stats


TAIL_FIELDS = {
    "buffer_wip_tail_negative_slack_ratio": "negative_slack_ratio",
    "buffer_wip_tail_min_slack": "min_slack",
    "buffer_wip_tail_avg_slack": "avg_slack",
    "buffer_wip_tail_slack_std": "slack_std",
    "buffer_wip_tail_slack_q25": "slack_q25",
    "buffer_wip_tail_negative_slack_sum": "negative_slack_sum",
}


class TailStateAlignmentTests(unittest.TestCase):
    def make_env(self, tails=(8.0, 20.0, 40.0), empty_buffer=False):
        orch = object.__new__(GlobalTimelineOrchestrator)
        orch.t = 10.0
        orch.M = 3
        orch.machine_free_time = np.asarray(tails, dtype=float)
        orch.buffer = [] if empty_buffer else [
            JobSpec(i, [OperationSpec(time_row=[work, work, work])],
                    {"due_date": due, "total_proc_time": work})
            for i, (work, due) in enumerate(((5.0, 20.0), (10.0, 40.0), (15.0, 60.0)))
        ]
        env = object.__new__(training.HLGateEnv)
        env.orch, env.M = orch, 3
        env.all_job_due_dates = {job.job_id: job.meta["due_date"] for job in orch.buffer}
        return env

    def test_training_and_evaluation_use_same_helper_and_six_values(self):
        self.assertIs(training.compute_buffer_wip_tail_slack_stats,
                      evaluation.compute_buffer_wip_tail_slack_stats)
        for tails in ((8.0, 20.0, 40.0), (0.0, 1.0, 2.0), (10.0, 10.0, 10.0)):
            env = self.make_env(tails)
            observed = env._get_buffer_stats(10.0)
            wip_tail = compute_wip_machine_tail_stats(env.orch.machine_free_time, 10.0, 3)
            tested = evaluation.compute_buffer_wip_tail_slack_stats(
                env.orch.buffer, env.all_job_due_dates, wip_tail)
            for state_name, metric_name in TAIL_FIELDS.items():
                self.assertAlmostEqual(observed[state_name], tested[metric_name])

    def test_mean_reference_does_not_change_greedy_eligibility(self):
        env = self.make_env()
        stats = env._get_buffer_stats(10.0)
        self.assertAlmostEqual(stats["buffer_wip_tail_min_slack"], -25.0 / 3.0)
        self.assertAlmostEqual(stats["buffer_wip_tail_negative_slack_ratio"], 1.0 / 3.0)
        self.assertEqual(env.orch.tail_slack_reference_time(10.0), 10.0)
        self.assertEqual(env.orch.greedy_buffer_candidates(10.0), [])
        self.assertEqual(stats["buffer_neg_slack_ratio"], 0.0)

    def test_empty_buffer_has_zero_tail_slack(self):
        env = self.make_env(empty_buffer=True)
        observed = env._get_buffer_stats(10.0)
        for state_name in TAIL_FIELDS:
            self.assertEqual(observed[state_name], 0.0)


if __name__ == "__main__":
    unittest.main()
