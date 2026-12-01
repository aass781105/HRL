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
        HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY,
        calculate_hl_gate_state, compute_wip_machine_tail_stats,
        get_hl_gate_state_dim,
        get_hl_is_last_step_index,
        get_hl_manual_state_dim,
        get_hl_manual_state_schema,
        project_hl_manual_state,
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

    def test_optional_due_date_state_uses_positive_pre_action_td_change(self):
        env = self.make_env()
        with patch.object(env.orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            legacy = env._observe()
            with patch.dict(vars(training.configs), dict(hl_use_due_date_td_increase_state=True)):
                for changes, expected in (([], 0), ([-20], 0), ([0], 0), ([20], 4), ([20, -5], 3)):
                    env._pending_due_changes = [dict(td_change=delta) for delta in changes]
                    actual = env._observe()
                    self.assertEqual(actual.shape, (35,))
                    self.assertEqual(actual[34], expected)
                    np.testing.assert_array_equal(actual[:34], legacy)

    def test_due_date_state_dim_and_encoder_split(self):
        config = SimpleNamespace(hl_use_due_date_td_increase_state=True,
                                 hl_use_ll_buffer_embedding=True, hl_ll_buffer_embedding_dim=8)
        self.assertEqual(get_hl_manual_state_dim(config), 35)
        self.assertEqual(get_hl_gate_state_dim(config), 43)
        self.assertEqual(get_hl_manual_state_schema(config), "state35_due_date_td_increase_v1")
        model = HLPPOGateNet(obs_dim=43, n_actions=3, hidden=16, num_layers=1,
                             manual_obs_dim=35, ll_embed_raw_dim=8)
        logits, _ = model(torch.zeros(1, 43))
        self.assertEqual(tuple(logits.shape), (1, 3))

    def test_due_date_memory_adds_six_scaled_values_without_changing_legacy_prefix(self):
        config = SimpleNamespace(hl_use_due_date_memory_state=True,
                                 hl_use_due_date_td_increase_state=True,
                                 hl_use_ll_buffer_embedding=True, hl_ll_buffer_embedding_dim=8)
        self.assertEqual(get_hl_manual_state_dim(config), 40)
        self.assertEqual(get_hl_gate_state_dim(config), 48)
        self.assertEqual(get_hl_manual_state_schema(config), "state40_due_date_memory_v1")
        env = self.make_env()
        with patch.object(env.orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            legacy = env._observe()
            env._due_date_state_memory = SimpleNamespace(
                features=lambda *_: (20, -1, -30, 2, 60, 15),
            )
            with patch.dict(vars(training.configs),
                            dict(hl_use_due_date_memory_state=True, hl_use_due_date_td_increase_state=True)):
                obs = env._observe()
        self.assertEqual(obs.shape, (40,))
        np.testing.assert_array_equal(obs[:34], legacy)
        np.testing.assert_array_equal(obs[34:], (4, -1, -6, 2, 12, 3))

    def test_worker_observation_log_counts_all_strictly_negative_tail_jobs(self):
        env = self.make_env(tails=(30., 40., 50.))
        # Tail slacks are -15, 0, +15, while ordinary slacks are all positive.
        with patch.object(env.orch, "compute_idle_stats", return_value=(0., 0.)), \
             patch.object(env.orch, "get_wip_job_stats", return_value={}):
            obs = env._observe()
        self.assertEqual(float(obs[1]), 0.)
        self.assertAlmostEqual(float(obs[32]), np.log1p(1), places=6)
        self.assertEqual(float(obs[33]), 3.)

    def test_state43_uses_actual_greedy_candidate_without_changing_state40(self):
        from due_date_events import DueDateStateMemory

        env = self.make_env()
        orch = env.orch
        older = JobSpec(40, [
            OperationSpec(time_row=[0, 10, 12]),
            OperationSpec(time_row=[20, 2, 0]),
        ], {"due_date": 20.0, "op_offset": 3})
        newer = JobSpec(41, [OperationSpec(time_row=[0, 5, 9])], {"due_date": 27.0})
        orch._last_jobs_snapshot = [older, newer]
        orch._last_full_rows = [
            dict(job=40, op=3, machine=1, start=5.0, end=15.0),
            dict(job=40, op=4, machine=0, start=30.0, end=50.0),
            dict(job=41, op=0, machine=1, start=30.0, end=35.0),
        ]
        memory = env._due_date_state_memory = DueDateStateMemory()
        for job in (older, newer, orch.buffer[0]):
            memory.record_change(dict(applied=True, job_id=job.job_id, old_due=60.0,
                                      new_due=job.meta["due_date"], td_change=1.0))
        with patch.multiple(training.configs, hl_use_due_date_memory_state=True,
                            hl_use_due_date_greedy_candidate_state=False), \
             patch.object(orch, "compute_idle_stats", return_value=(0.0, 0.0)), \
             patch.object(orch, "get_wip_job_stats", return_value={}):
            state40 = env._observe()
            training.configs.hl_use_due_date_greedy_candidate_state = True
            state43 = env._observe()
            self.assertEqual(orch.greedy_due_date_candidates(10, memory.pending_job_ids())[1], 40)
            self.assertEqual(get_hl_manual_state_dim(training.configs), 43)
            self.assertEqual(get_hl_manual_state_schema(training.configs),
                             "state43_due_date_greedy_candidate_v1")
            self.assertEqual(state43.shape, (43,))
            np.testing.assert_array_equal(state43[:40], state40)
            # TD=30; bound includes the running op through 15, then fastest duration 2.
            np.testing.assert_allclose(state43[40:], (6.0, 0.6, 4.0))
            env.t_now = 30.0  # Starts at the decision time are still movable.
            np.testing.assert_allclose(env._observe()[40:], (6.0, -2.4, 4.0))
            env.t_now = 31.0  # Both scheduled jobs are frozen; the buffer tag is ignored.
            np.testing.assert_array_equal(env._observe()[40:], (0.0, 0.0, 0.0))
        model = HLPPOGateNet(obs_dim=43, n_actions=3, hidden=16, num_layers=1)
        logits, value = model(torch.from_numpy(state43).unsqueeze(0))
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertTrue(torch.isfinite(value).all())

    def test_candidate_state_requires_due_date_memory(self):
        with self.assertRaisesRegex(ValueError, "requires the due-date memory state"):
            get_hl_gate_state_dim(SimpleNamespace(hl_use_due_date_greedy_candidate_state=True))

    def test_state44_groups_optimistic_negative_slack_with_wip_without_changing_legacy_values(self):
        from train_hl_ppo_gate import is_last_step_from_obs

        env = self.make_env()
        orch = env.orch
        orch.buffer[0].meta["due_date"] = 1.0
        orch._last_jobs_snapshot = [
            JobSpec(40, [OperationSpec(time_row=[10, 0, 0]), OperationSpec(time_row=[20, 2, 0])],
                    {"due_date": 14.0, "op_offset": 3}),
            JobSpec(41, [OperationSpec(time_row=[0, 5, 0])], {"due_date": 40.0}),
            JobSpec(42, [OperationSpec(time_row=[2, 0, 0])], {"due_date": 1.0}),
        ]
        orch._last_full_rows = [
            dict(job=40, op=3, machine=0, start=5.0, end=15.0),
            dict(job=40, op=4, machine=0, start=30.0, end=50.0),
            dict(job=41, op=0, machine=1, start=30.0, end=35.0),
            dict(job=42, op=0, machine=0, start=3.0, end=5.0),
        ]
        with patch.multiple(training.configs, hl_use_due_date_memory_state=True,
                            hl_use_due_date_greedy_candidate_state=True,
                            hl_use_wip_optimistic_negative_slack_state=False,
                            hl_use_wip_td_gap_state=False), \
             patch.object(orch, "compute_idle_stats", return_value=(0.0, 0.0)):
            state43 = env._observe()
            self.assertNotIn(HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY, orch.get_wip_job_stats(10))
            training.configs.hl_use_wip_optimistic_negative_slack_state = True
            wip_stats = orch.get_wip_job_stats(10)
            self.assertEqual(wip_stats["wip_job_count"], 2)
            self.assertEqual(wip_stats["wip_job_planned_td"], 36.0)
            self.assertEqual(wip_stats[HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY], 3.0)
            state44 = env._observe()
            self.assertEqual(state44.shape, (44,))
            self.assertEqual(get_hl_manual_state_dim(training.configs), 44)
            self.assertTrue(get_hl_manual_state_schema(training.configs).startswith("state44_"))
            self.assertAlmostEqual(float(state44[14]), 3.0 / 5.0)
            np.testing.assert_array_equal(np.delete(state44, 14), state43)
            last_index = get_hl_is_last_step_index(training.configs)
            self.assertEqual(last_index, HL_IS_LAST_STEP_INDEX + 1)
            self.assertEqual(state44[last_index], 1.0)
            env.events_done -= 1
            nonterminal = env._observe()
            decision_batch = np.stack([state44, nonterminal])
            np.testing.assert_array_equal(is_last_step_from_obs(decision_batch), [True, False])
            self.assertEqual(is_last_step_from_obs(torch.from_numpy(decision_batch)).tolist(), [True, False])
            # With no schedulable suffix, the feature is still present and zero.
            self.assertEqual(orch.get_wip_job_stats(60)[HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY], 0.0)
            training.configs.hl_use_wip_td_gap_state = True
            state45 = env._observe()
            self.assertEqual(state45.shape, (45,))
            self.assertAlmostEqual(float(state45[15]), (36.0 - 3.0) / 5.0, places=6)
            np.testing.assert_array_equal(np.delete(state45, 15), nonterminal)

    def test_priority4_ablation_projects_state45_and_preserves_last_flag(self):
        from train_hl_ppo_gate import is_last_step_from_obs

        flags = dict(hl_use_due_date_memory_state=True,
                     hl_use_due_date_greedy_candidate_state=True,
                     hl_use_wip_optimistic_negative_slack_state=True,
                     hl_use_wip_td_gap_state=True,
                     hl_ablate_state45_priority4=False,
                     hl_ablate_state45_s28=False)
        removed = [1, 6, 8, 9, 12, 16, 17, 22, 23, 26, 29, 39]
        env = self.make_env()
        with patch.dict(vars(training.configs), flags):
            for pending in (True, False):
                env._pending_arrival = pending
                full = env._observe()
                with patch.dict(vars(training.configs), {"hl_ablate_state45_priority4": True}):
                    reduced = env._observe()
                    self.assertEqual(get_hl_gate_state_dim(training.configs), 33)
                    self.assertEqual(get_hl_manual_state_schema(training.configs),
                                     "state33_from_state45_priority4_v1")
                    self.assertEqual(get_hl_is_last_step_index(training.configs), 17)
                    np.testing.assert_array_equal(reduced, np.delete(full, removed))
                    self.assertEqual(bool(is_last_step_from_obs(reduced)), pending)
                    self.assertEqual(bool(is_last_step_from_obs(torch.from_numpy(reduced))), pending)
                    with patch.dict(vars(training.configs), {"hl_ablate_state45_s28": True}):
                        without_s28 = env._observe()
                        self.assertEqual(get_hl_gate_state_dim(training.configs), 32)
                        self.assertEqual(get_hl_manual_state_schema(training.configs),
                                         "state32_from_state45_priority4_no_s28_v1")
                        np.testing.assert_array_equal(without_s28, np.delete(full, removed + [28]))
                        np.testing.assert_array_equal(without_s28, np.delete(reduced, 18))
                        self.assertEqual(get_hl_is_last_step_index(training.configs), 17)
                        self.assertEqual(bool(is_last_step_from_obs(without_s28)), pending)

    def test_priority4_ablation_rejects_non_state45_layout(self):
        config = SimpleNamespace(hl_ablate_state45_priority4=True)
        with self.assertRaisesRegex(ValueError, "requires the full State45"):
            get_hl_gate_state_dim(config)

    def test_s28_ablation_requires_priority4(self):
        config = SimpleNamespace(hl_ablate_state45_s28=True)
        with self.assertRaisesRegex(ValueError, "requires the priority-4 State33"):
            get_hl_gate_state_dim(config)

    def test_current_time_replaces_only_s28_and_updates_at_due_events(self):
        flags = dict(hl_use_due_date_memory_state=True,
                     hl_use_due_date_greedy_candidate_state=True,
                     hl_use_wip_optimistic_negative_slack_state=True,
                     hl_use_wip_td_gap_state=True,
                     hl_ablate_state45_priority4=True,
                     hl_ablate_state45_s28=False,
                     hl_state45_s28_use_current_time=False)
        env = self.make_env()
        with patch.dict(vars(training.configs), flags):
            for pending, now in ((True, 10.0), (False, 12.0)):
                env._pending_arrival, env.t_now = pending, now
                original = env._observe()
                with patch.dict(vars(training.configs), {"hl_state45_s28_use_current_time": True}):
                    actual = env._observe()
                    self.assertEqual(get_hl_gate_state_dim(training.configs), 33)
                    self.assertEqual(get_hl_manual_state_schema(training.configs),
                                     "state33_from_state45_priority4_current_time_v1")
                    self.assertNotAlmostEqual(float(original[18]), now / env.time_scale)
                    self.assertAlmostEqual(float(actual[18]), now / env.time_scale, places=6)
                    np.testing.assert_array_equal(np.delete(actual, 18), np.delete(original, 18))
                    self.assertEqual(bool(actual[get_hl_is_last_step_index(training.configs)]), pending)
            with patch.dict(vars(training.configs), {"hl_state45_s28_use_current_time": True,
                                                     "hl_ablate_state45_s28": True}):
                with self.assertRaisesRegex(ValueError, "with s28 retained"):
                    get_hl_gate_state_dim(training.configs)

    def test_selected6_keeps_state33_current_time_and_last_arrival(self):
        from train_hl_ppo_gate import is_last_step_from_obs

        flags = dict(hl_use_due_date_memory_state=True,
                     hl_use_due_date_greedy_candidate_state=True,
                     hl_use_wip_optimistic_negative_slack_state=True,
                     hl_use_wip_td_gap_state=True,
                     hl_ablate_state45_priority4=True,
                     hl_ablate_state45_s28=False,
                     hl_state45_s28_use_current_time=True,
                     hl_ablate_state33_selected6=False)
        env = self.make_env()
        raw = np.arange(45, dtype=np.float32)
        remove = [12, 15, 20, 23, 25, 32]
        with patch.dict(vars(training.configs), flags):
            base_slots = project_hl_manual_state(raw, training.configs, current_time_scaled=123.0)
            for pending, now in ((True, 10.0), (False, 12.0)):
                env._pending_arrival, env.t_now = pending, now
                state33 = env._observe()
                with patch.dict(vars(training.configs), {"hl_ablate_state33_selected6": True}):
                    self.assertEqual(get_hl_gate_state_dim(training.configs), 27)
                    self.assertEqual(get_hl_manual_state_schema(training.configs),
                                     "state27_from_state45_priority4_current_time_selected6_v1")
                    slots = project_hl_manual_state(raw, training.configs, current_time_scaled=123.0)
                    np.testing.assert_array_equal(slots, np.delete(base_slots, remove))
                    obs = env._observe()
                    np.testing.assert_array_equal(obs, np.delete(state33, remove))
                    self.assertAlmostEqual(float(obs[16]), now / env.time_scale, places=6)
                    self.assertEqual(get_hl_is_last_step_index(training.configs), 15)
                    self.assertEqual(bool(is_last_step_from_obs(obs)), pending)

    def test_selected6_requires_the_current_time_layout(self):
        config = SimpleNamespace(hl_ablate_state45_priority4=True, hl_ablate_state33_selected6=True)
        with self.assertRaisesRegex(ValueError, "requires the State33 CurrentTime"):
            get_hl_gate_state_dim(config)

    def test_remaining7_preserves_state27_current_time_and_last_arrival(self):
        from train_hl_ppo_gate import is_last_step_from_obs

        flags = dict(hl_use_due_date_memory_state=True,
                     hl_use_due_date_greedy_candidate_state=True,
                     hl_use_wip_optimistic_negative_slack_state=True,
                     hl_use_wip_td_gap_state=True,
                     hl_ablate_state45_priority4=True,
                     hl_ablate_state45_s28=False,
                     hl_state45_s28_use_current_time=True,
                     hl_ablate_state33_selected6=True,
                     hl_ablate_state33_remaining7=False)
        env = self.make_env()
        raw = np.arange(45, dtype=np.float32)
        remove = [3, 5, 6, 8, 12, 17, 23]
        with patch.dict(vars(training.configs), flags):
            base_slots = project_hl_manual_state(raw, training.configs, current_time_scaled=123.0)
            for pending, now in ((True, 10.0), (False, 12.0)):
                env._pending_arrival, env.t_now = pending, now
                state27 = env._observe()
                with patch.dict(vars(training.configs), {"hl_ablate_state33_remaining7": True}):
                    self.assertEqual(get_hl_gate_state_dim(training.configs), 20)
                    self.assertEqual(get_hl_manual_state_schema(training.configs),
                                     "state20_from_state45_priority4_current_time_priority3_v1")
                    slots = project_hl_manual_state(raw, training.configs, current_time_scaled=123.0)
                    np.testing.assert_array_equal(slots, np.delete(base_slots, remove))
                    obs = env._observe()
                    np.testing.assert_array_equal(obs, np.delete(state27, remove))
                    self.assertAlmostEqual(float(obs[11]), now / env.time_scale, places=6)
                    self.assertEqual(get_hl_is_last_step_index(training.configs), 10)
                    self.assertEqual(bool(is_last_step_from_obs(obs)), pending)

    def test_remaining7_requires_the_state27_layout(self):
        config = SimpleNamespace(hl_ablate_state45_priority4=True,
                                 hl_state45_s28_use_current_time=True,
                                 hl_ablate_state33_remaining7=True)
        with self.assertRaisesRegex(ValueError, "requires the State27 CurrentTime"):
            get_hl_gate_state_dim(config)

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
