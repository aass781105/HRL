"""Cumulative arrival features use only jobs and times already observed."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from model.hl_gate_state import CumulativeArrivalStats, calculate_hl_gate_state


def job(jid, work, due):
    return SimpleNamespace(job_id=jid, meta={"total_proc_time": work, "due_date": due}, operations=[])


class CumulativeArrivalTests(unittest.TestCase):
    def test_empty_history_is_zero(self):
        stats = CumulativeArrivalStats()
        self.assertTrue(all(value == 0.0 for value in stats.snapshot(0.0).values()))

    def test_population_moments_weight_jobs_not_arrival_batches(self):
        stats = CumulativeArrivalStats()
        stats.record(10.0, [job(1, 5.0, 20.0), job(2, 10.0, 40.0)])
        stats.record(30.0, [job(3, 15.0, 60.0)])
        observed = stats.snapshot(30.0)
        self.assertEqual(stats.event_count, 2)
        self.assertEqual(stats.job_count, 3)
        self.assertAlmostEqual(observed["arrival_event_rate"], 2.0 / 30.0)
        self.assertEqual(observed["arrival_mean_jobs"], 1.5)
        self.assertAlmostEqual(observed["arrival_slack_mean"], np.mean([5.0, 20.0, 15.0]))
        self.assertAlmostEqual(observed["arrival_slack_std"], np.std([5.0, 20.0, 15.0], ddof=0))

    def test_arrival_slack_is_frozen_after_wait_or_job_mutation(self):
        item = job(1, 5.0, 20.0)
        stats = CumulativeArrivalStats()
        stats.record(10.0, [item])
        item.meta.update(total_proc_time=999.0, due_date=-999.0)
        observed = stats.snapshot(100.0)
        self.assertEqual(observed["arrival_slack_mean"], 5.0)
        self.assertEqual(observed["arrival_slack_std"], 0.0)
        self.assertAlmostEqual(observed["arrival_event_rate"], 0.01)

    def test_empty_arrival_counts_as_event_not_job(self):
        stats = CumulativeArrivalStats()
        stats.record(10.0, [])
        stats.record(20.0, [job(1, 5.0, 15.0)])
        observed = stats.snapshot(20.0)
        self.assertEqual(observed["arrival_event_rate"], 0.1)
        self.assertEqual(observed["arrival_mean_jobs"], 0.5)
        self.assertEqual(observed["arrival_slack_mean"], -10.0)
        self.assertEqual(observed["arrival_slack_std"], 0.0)

    def test_zero_time_and_independent_episode_history(self):
        old = CumulativeArrivalStats()
        old.record(0.0, [job(1, 5.0, 20.0)])
        self.assertEqual(old.snapshot(0.0)["arrival_event_rate"], 0.0)
        fresh = CumulativeArrivalStats()
        self.assertEqual(fresh.event_count, 0)
        self.assertEqual(fresh.job_count, 0)
        self.assertEqual(fresh.snapshot(20.0)["arrival_slack_mean"], 0.0)

    def test_times_are_causal_and_monotone(self):
        stats = CumulativeArrivalStats()
        stats.record(10.0, [])
        for value in (9.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                stats.record(value, [])
            with self.assertRaises(ValueError):
                stats.snapshot(value)
        self.assertEqual(stats.event_count, 1)

    def test_due_date_lookup_and_work_fallback_match_ordinary_slack(self):
        item = SimpleNamespace(job_id=1, meta={"total_proc_time": 0.0, "due_date": 999.0},
                               operations=[SimpleNamespace(avg_proc_time=3.0), SimpleNamespace(avg_proc_time=2.0)])
        stats = CumulativeArrivalStats()
        stats.record(10.0, [item], {1: 20.0})
        self.assertEqual(stats.snapshot(10.0)["arrival_slack_mean"], 5.0)

    def test_state_scales_rate_and_time_features(self):
        state = calculate_hl_gate_state(
            0, [0.0], 10.0, 1, 0, 5.0, 0.0, 0.0,
            arrival_history_stats={"arrival_event_rate": 0.2, "arrival_mean_jobs": 2.0,
                                   "arrival_slack_mean": -10.0, "arrival_slack_std": 15.0})
        self.assertEqual(state.shape, (34,))
        np.testing.assert_array_equal(state[28:32], [1.0, 2.0, -2.0, 3.0])
        self.assertEqual(state[32], 0.0)

    def test_training_arrival_hook_excludes_initial_buffer_and_baseline(self):
        with patch.object(sys, "argv", [sys.argv[0]]):
            from hl_gate_env import HLGateEnv
        env = object.__new__(HLGateEnv)
        initial = job(99, 1.0, 1000.0)
        arrived = job(1, 5.0, 20.0)
        orch = SimpleNamespace(buffer=[initial])
        gen = SimpleNamespace(generate_burst=lambda _t: [arrived], sample_next_time=lambda t: t + 10.0)
        history = CumulativeArrivalStats()
        due = {}
        env._advance_sim_to_next_arrival(gen, orch, due, 10.0, arrival_history=history)
        self.assertEqual(history.job_count, 1)
        self.assertEqual(history.snapshot(10.0)["arrival_slack_mean"], 5.0)
        env._advance_sim_to_next_arrival(gen, orch, due, 20.0)
        self.assertEqual(history.event_count, 1)


if __name__ == "__main__":
    unittest.main()
