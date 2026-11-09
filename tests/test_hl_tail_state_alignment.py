"""Training and evaluation share 34 features with earliest-tail urgency."""

import ast
from contextlib import redirect_stdout
import csv
import io
import inspect
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

with patch.object(sys, "argv", [sys.argv[0]]):
    import hl_gate_env as training
    import hrl_main as evaluation
    from hrl_orchestrator import GlobalTimelineOrchestrator, JobSpec, OperationSpec
    from model.hl_gate_state import (
        CumulativeArrivalStats,
        HL_GATE_STATE_DIM, HL_IS_LAST_STEP_INDEX,
        calculate_hl_gate_state, compute_wip_machine_tail_stats,
        get_hl_gate_state_dim,
    )
    from model.hl_ppo_gate_model import HLPPOGateNet


class TailStateAlignmentTests(unittest.TestCase):
    def make_env(self, tails=(8.0, 20.0, 40.0), empty_buffer=False):
        orch = object.__new__(GlobalTimelineOrchestrator)
        orch.t = 10.0
        orch.M = 3
        orch.machine_free_time = np.asarray(tails, dtype=float)
        orch._last_jobs_snapshot = []
        orch._last_full_rows = []
        orch.buffer = [] if empty_buffer else [
            JobSpec(i, [OperationSpec(time_row=[work, work, work])],
                    {"due_date": due, "total_proc_time": work})
            for i, (work, due) in enumerate(((5.0, 20.0), (10.0, 40.0), (15.0, 60.0)))
        ]
        env = object.__new__(training.HLGateEnv)
        env.orch, env.M = orch, 3
        env.t_now, env.time_scale = 10.0, 5.0
        env._prev_arrival_time = 7.0
        env.event_horizon, env.events_done = 20, 19
        env.steps_since_last_release, env.agent_release_count = 3, 2
        env.use_ll_buffer_embedding = False
        env.decision_interval_override = 1
        env.all_job_due_dates = {job.job_id: job.meta["due_date"] for job in orch.buffer}
        env.arrival_history = CumulativeArrivalStats()
        return env

    def test_training_stats_only_contain_ordinary_slack_and_work(self):
        for tails in ((8.0, 20.0, 40.0), (0.0, 1.0, 2.0), (10.0, 10.0, 10.0)):
            env = self.make_env(tails)
            observed = env._get_buffer_stats(10.0)
            self.assertFalse(any("tail" in key for key in observed))
            tested = evaluation.compute_buffer_slack_stats(
                env.orch.buffer, env.all_job_due_dates, 10.0)
            self.assertEqual(observed["min_slack"], tested["min_slack"])
            self.assertEqual(observed["avg_slack"], tested["avg_slack"])
            self.assertEqual(set(observed), {
                "buffer_neg_slack_ratio", "min_slack", "avg_slack", "slack_std",
                "slack_q25", "neg_slack_sum", "total_work",
            })

    def test_training_and_evaluation_share_34_feature_state_and_model(self):
        self.assertIs(training.calculate_hl_gate_state, evaluation.calculate_hl_gate_state)
        env = self.make_env()
        with patch.object(env.orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            obs = env._observe()
        self.assertEqual(HL_GATE_STATE_DIM, 34)
        self.assertEqual(obs.shape, (34,))
        self.assertEqual(obs[HL_IS_LAST_STEP_INDEX], 1.0)
        self.assertAlmostEqual(float(obs[26]), (70.0 / 3.0) / 5.0, places=6)
        self.assertAlmostEqual(float(obs[27]), (40.0 / 3.0) / 5.0, places=6)
        model = HLPPOGateNet(obs_dim=34, n_actions=3, hidden=16, num_layers=1)
        logits, value = model(torch.from_numpy(obs).unsqueeze(0))
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(value).all())

    def test_embedding_dimension_keeps_34_manual_features(self):
        config = SimpleNamespace(hl_use_ll_buffer_embedding=True, hl_ll_buffer_embedding_dim=128)
        self.assertEqual(get_hl_gate_state_dim(config), 162)

    def test_worker_observation_log_counts_all_strictly_negative_tail_jobs(self):
        env = self.make_env(tails=(30., 40., 50.))
        # Tail slacks are -15, 0, +15, while ordinary slacks are all positive.
        with patch.object(env.orch, "compute_idle_stats", return_value=(0., 0.)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            obs = env._observe()
        self.assertEqual(float(obs[1]), 0.)
        self.assertAlmostEqual(float(obs[32]), np.log1p(1), places=6)
        self.assertEqual(float(obs[33]), 3.)

    def test_release_counters_do_not_affect_observation(self):
        env = self.make_env()
        with patch.object(env.orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            before = env._observe()
            env.steps_since_last_release = 9999
            env.agent_release_count = 9999
            np.testing.assert_array_equal(before, env._observe())

    def test_terminal_detection_uses_shifted_flag_not_machine_tail(self):
        from train_hl_ppo_gate import is_last_step_from_obs

        self.assertEqual(HL_IS_LAST_STEP_INDEX, 25)
        for dimension in (34, 162):
            obs = np.zeros((2, dimension), dtype=np.float32)
            obs[0, HL_IS_LAST_STEP_INDEX] = 1.0
            obs[1, 26:] = 100.0
            np.testing.assert_array_equal(is_last_step_from_obs(obs), [True, False])
            self.assertEqual(is_last_step_from_obs(torch.from_numpy(obs)).tolist(), [True, False])

    def test_empty_buffer_has_zero_ordinary_slack(self):
        observed = self.make_env(empty_buffer=True)._get_buffer_stats(10.0)
        self.assertTrue(all(value == 0.0 for value in observed.values()))

    def test_removed_tail_values_do_not_affect_observation(self):
        env = self.make_env()
        stats = env._get_buffer_stats(10.0)
        kwargs = dict(
            buffer_size=3, machine_free_time=env.orch.machine_free_time,
            t_now=10.0, n_machines=3, obs_buffer_cap=0, time_scale=5.0,
            weighted_idle=0.0, unweighted_idle=0.0,
            wip_machine_tail_stats=compute_wip_machine_tail_stats(
                env.orch.machine_free_time, 10.0, 3),
        )
        obs = calculate_hl_gate_state(buffer_stats=stats, **kwargs)
        extra = {"buffer_wip_tail_" + suffix: 999999.0 for suffix in (
            "negative_slack_ratio", "min_slack", "avg_slack",
            "slack_std", "slack_q25", "negative_slack_sum",
        )}
        np.testing.assert_array_equal(
            obs, calculate_hl_gate_state(buffer_stats={**stats, **extra}, **kwargs))

    def test_evaluation_csv_exports_all_34_features_without_op1_or_cadence(self):
        tree = ast.parse(inspect.getsource(evaluation.run_event_driven_until_nevents))
        assignments = {
            target.id: node.value
            for node in tree.body[0].body if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name)
        }
        order = ast.literal_eval(assignments["obs_csv_order"])
        headers = ast.literal_eval(assignments["obs_headers"])
        observation_headers = headers[5:headers.index("Baseline_Step_TD")]
        self.assertEqual(sorted(order), list(range(34)))
        self.assertEqual(len(observation_headers), len(order))
        self.assertFalse(any("Buffer_WIP_Tail" in key for key in observation_headers))
        self.assertEqual(observation_headers[-2:], [
            "Log_Buffer_Tail_NegSlack_Count", "Norm_Buffer_Tail_NegSlack_Sum"])
        self.assertFalse(any("OP1" in key for key in observation_headers))
        self.assertNotIn("Log_Steps_Since_Last_Release", observation_headers)
        self.assertNotIn("Release_Rate_So_Far", observation_headers)

    def test_main_evaluation_writes_matching_34_feature_csv_rows_without_op1_probe(self):
        from test_dynamic_lower_methods import MaskPolicy

        policy = MaskPolicy()
        policy.eval = lambda: policy
        settings = {
            "device": "cpu", "scheduler_type": "PPO", "ll_ppo_model_path": "",
            "hl_gate_policy": "slack_greedy_only", "hl_action_mode": "lower_methods",
            "hl_env_scenario": "custom", "hl_env_scenario_resolved": "",
            "hl_td_signal_source": "agent_only", "hl_td_credit_mode": "step_only",
            "hl_use_ll_buffer_embedding": False, "hl_gate_decision_interval": 2,
            "n_m": 3, "init_jobs": 2, "low": 2, "high": 15,
            "arrival_mode": "uniform", "interarrival_uniform_low": 2.0,
            "interarrival_uniform_high": 3.0, "hl_burst_size_mode": "fixed",
            "hl_burst_size_low": 1, "hl_burst_size_high": 1,
            "hl_bottleneck_order_prob": 0.0, "ll_rollout_k": 1,
            "ll_eval_action_selection": "greedy", "fast_mode": True,
            "greedy_buffer_selection": "negative_tail_slack", "greedy_max_orders_per_release": 5,
            "greedy_variant": "baseline", "greedy_swap_candidates": 0,
            "greedy_swap_passes": 0, "hl_release_log_all_steps": True,
        }
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(vars(evaluation.configs), settings), \
             patch("hrl_orchestrator.ll_ppo_initialize", return_value=SimpleNamespace(policy=policy)), \
             patch.object(GlobalTimelineOrchestrator, "get_candidate_op1_slack", side_effect=AssertionError("No OP1 probe")), \
             patch.object(evaluation, "calculate_hl_gate_state", wraps=calculate_hl_gate_state) as calculate, \
             redirect_stdout(io.StringIO()):
            evaluation.run_event_driven_until_nevents(
                max_events=2, interarrival_mean=2.5, burst_K=1,
                plot_global_dir=directory, write_outputs=True, seed_override=123,
            )
            self.assertEqual(calculate.call_count, 2)
            path = next(Path(directory).rglob("*_agent_state.csv"))
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertTrue(all(len(row) == len(rows[0]) for row in rows[1:]))
            start = 5
            end = rows[0].index("Baseline_Step_TD")
            self.assertEqual(end - start, 34)
            for row, call in zip(rows[1:3], calculate.call_args_list):
                expected = calculate_hl_gate_state(*call.args, **call.kwargs)
                # CSV groups WIP count features before urgency, unlike the model vector.
                order = list(range(10)) + [14, 17, 12, 10, 11, 13, 15, 16] + list(range(18, 34))
                np.testing.assert_allclose(
                    np.asarray(row[start:end], dtype=float), expected[order], atol=1e-6)
                self.assertAlmostEqual(
                    float(expected[28]), int(row[0]) * 8.5 / call.args[2], places=6)
                self.assertEqual(expected[29], 1.0)

            raw_path = next(Path(directory).rglob("*_raw_state.csv"))
            with raw_path.open(newline="", encoding="utf-8") as handle:
                raw_rows = list(csv.DictReader(handle))
            for raw, call in zip(raw_rows[:2], calculate.call_args_list):
                expected = calculate_hl_gate_state(*call.args, **call.kwargs)
                tail_count = float(raw["Raw_Buffer_Tail_NegSlack_Count"])
                self.assertTrue(tail_count.is_integer())
                self.assertEqual(tail_count, call.kwargs["buffer_tail_slack_stats"]["negative_slack_count"])
                self.assertAlmostEqual(np.log1p(float(raw["Raw_Buffer_Tail_NegSlack_Count"])),
                                       float(expected[32]), places=6)
                self.assertAlmostEqual(float(raw["Raw_Buffer_Tail_NegSlack_Sum"]) / call.args[5],
                                       float(expected[33]), places=5)
                self.assertNotIn("Raw_Candidate_OP1_Slack", raw)

            release_path = next(Path(directory).rglob("*_release_log.csv"))
            with release_path.open(newline="", encoding="utf-8") as handle:
                release_rows = list(csv.DictReader(handle))
            self.assertEqual(release_rows[0]["Record_Type"], "INIT")
            self.assertEqual(int(release_rows[0]["Buffer_Tail_NegSlack_Count"]), 0)
            self.assertEqual(float(release_rows[0]["Buffer_Tail_NegSlack_Sum"]), 0.)
            self.assertEqual(release_rows[0]["Greedy_Available"], "0")
            step_rows = [row for row in release_rows if row["Record_Type"] == "STEP"]
            for row, call in zip(step_rows, calculate.call_args_list):
                self.assertEqual(int(row["Buffer_Tail_NegSlack_Count"]),
                                 call.kwargs["buffer_tail_slack_stats"]["negative_slack_count"])

            # Interval-two training still records every arrival, not just decisions.
            env = training.HLGateEnv(
                n_machines=3, heuristic="PPO", interarrival_mean=2.5,
                burst_K=1, event_horizon=4, init_jobs=2, decision_interval_override=2)
            try:
                obs, _ = env.reset(seed=123, options={"needs_baseline": False})
                self.assertEqual(env.arrival_history.event_count, 2)
                self.assertEqual(env.arrival_history.job_count, 2)
                self.assertEqual(obs[29], 1.0)
                obs, _, done, _, _ = env.step(0)
                self.assertFalse(done)
                self.assertEqual(env.arrival_history.event_count, 4)
                self.assertEqual(env.arrival_history.job_count, 4)
                self.assertAlmostEqual(float(obs[28]), 4.0 * 8.5 / env.t_now, places=6)
                _, _, done, _, _ = env.step(0)
                self.assertTrue(done)
                self.assertEqual(env.arrival_history.event_count, 4)
                env.reset(seed=123, options={"needs_baseline": False})
                self.assertEqual(env.arrival_history.event_count, 2)
                self.assertEqual(env.arrival_history.job_count, 2)
            finally:
                env.close()

    def test_training_observation_exposes_history_without_updating_it(self):
        env = self.make_env()
        env.arrival_history.record(10.0, env.orch.buffer, env.all_job_due_dates)
        with patch.object(env.orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            before = env._observe()
            env.orch.buffer.clear()
            after = env._observe()
        np.testing.assert_allclose(before[28:32], [0.5, 3.0, 4.0, np.sqrt(150.0) / 5.0], atol=1e-6)
        np.testing.assert_array_equal(before[28:32], after[28:32])
        self.assertEqual(env.arrival_history.event_count, 1)


if __name__ == "__main__":
    unittest.main()
