import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(sys, "argv", [sys.argv[0]]):
    import hl_gate_env as gate


class FlushOrchestrator:
    def __init__(self):
        self.buffer = [SimpleNamespace(meta={}, operations=[])]
        self._last_full_rows = []
        self.flushed = False
        self.calls = []

    def event_release_and_reschedule(self, t, event_id=None, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("select_buffer") is False:
            self.buffer.clear()
            self.flushed = True
        return {}

    def get_total_tardiness_estimate(self, due):
        return 40.0

    def get_final_kpi_stats(self, due):
        return {"tardiness": 100.0, "makespan": 200.0}


class TerminalFlushTests(unittest.TestCase):
    def test_flush_is_included_in_td_and_stability_once(self):
        env = object.__new__(gate.HLGateEnv)
        for key, value in dict(
            hl_action_mode="ppo_anchor_methods", t_now=10.0, t_next=11.0,
            events_done=0, event_horizon=1, _prev_arrival_time=0.0,
            _last_release_event_idx=0, _last_release_td=10.0,
            _last_release_mk=0.0,
            baseline_event_td=[20.0], baseline_final_td=30.0,
            baseline_final_mk=0.0, baseline_release_count=0,
            baseline_cadence=1, baseline_event_cadence=1,
            all_job_due_dates={}, time_scale=1.0, release_count=0,
            agent_release_count=0, steps_since_last_release=0,
            episode_tardiness=0.0, orch=FlushOrchestrator(),
        ).items():
            setattr(env, key, value)
        metrics = dict(abs_start_time_deviation=20.0, pair_flip_count=2,
                       machine_change_count=1, common_operation_count=3)
        with patch.object(env, "_resolve_td_signal_source", return_value="agent_only"), \
             patch.object(env, "_resolve_td_credit_mode", return_value="step_only"), \
             patch.object(env, "_resolve_td_coef", return_value=1.0), \
             patch.object(gate, "compute_dynamic_stability_counts", side_effect=lambda *args: dict(metrics)), \
             patch.object(gate, "compute_release_stability_cost", return_value=4.0):
            _, info, done = env._single_arrival_step(2)
        self.assertTrue(done)
        self.assertTrue(env.orch.flushed)
        self.assertEqual(env.orch.calls[-1]["lower_method"], "ppo_reschedule")
        self.assertFalse(env.orch.calls[-1]["select_buffer"])
        self.assertEqual(info["reward_td_penalty"], -90.0)
        self.assertEqual(info["actual_td"], 100.0)
        self.assertEqual(env._last_release_td, 100.0)
        self.assertEqual(info["release_stability_cost"], 8.0)
        self.assertEqual(info["stability_cost_total"], 8.0)
        self.assertEqual(env.release_abs_start_time_deviation, 40.0)
        self.assertEqual(env.release_pair_flip_count, 4)
        self.assertEqual(env.release_machine_change_count, 2)
        self.assertAlmostEqual(info["reward_stability_penalty"],
                               -8.0 * gate.configs.hl_stability_reward_coef)
