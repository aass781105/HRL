import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with patch.object(sys, "argv", [sys.argv[0]]):
    from hl_gate_env import (
        HOLD_ACTION,
        HLGateEnv,
        LOWER_METHODS,
        PPO_ANCHOR_RATIOS,
        get_hl_action_dim,
        get_hl_action_mask,
        get_hl_action_names,
        lower_method_for_action,
        mask_hl_action_logits,
    )
    from model.hl_ppo_gate_model import HLPPOGateNet
    from hrl_main import compute_composite_objective, compute_dynamic_stability_counts
    from params import configs
    from stability_metrics import compute_release_stability_cost
    from train_hl_ppo_gate import (
        collect_episode_batch_vectorized,
        is_release_action,
        merge_episode_batch,
        update_ppo,
        vector_action_masks_from_info,
    )


class RecordingOrchestrator:
    def __init__(self):
        self.calls = []
        self.ticks = []
        self.buffer = []
        self.total_td = 0.0
        self.machine_free_time = np.array([0.0], dtype=float)

    def event_release_and_reschedule(
        self,
        t_e,
        event_id=None,
        *,
        lower_method=None,
        ppo_anchor_ratio=None,
        select_buffer=True,
    ):
        self.calls.append((float(t_e), event_id, lower_method, ppo_anchor_ratio))
        return {"event": "batch_finalized"}

    def get_total_tardiness_estimate(self, _due_dates):
        return self.total_td

    def tick_without_release(self, t_e):
        self.ticks.append(float(t_e))
        return {"event": "hold_tick"}

    def get_final_kpi_stats(self, _due_dates):
        return {"tardiness": 0.0, "makespan": 1.0}


class OneStepVectorEnv:
    def step(self, actions):
        n = len(actions)
        zeros = np.zeros(n, dtype=np.float32)
        infos = {
            "event_id": np.ones(n, dtype=np.int64),
            "actual_td": zeros,
            "baseline_event_td": zeros,
            "reward_buffer_penalty": zeros,
            "reward_td_penalty": zeros,
            "reward_stability_penalty": zeros,
            "reward_mk_penalty": zeros,
            "episode_makespan": np.ones(n, dtype=np.float32),
            "episode_tardiness": zeros,
            "release_count": np.ones(n, dtype=np.int64),
        }
        return (np.zeros((n, 8), dtype=np.float32), zeros, np.ones(n, dtype=bool),
                np.zeros(n, dtype=bool), infos)


class FiveActionUpperTests(unittest.TestCase):
    def setUp(self):
        self.old = {
            name: getattr(configs, name, None)
            for name in ("hl_action_mode", "hl_gate_decision_interval", "scheduler_type", "ll_eval_action_selection")
        }
        configs.hl_action_mode = "ppo_anchor_methods"
        configs.hl_gate_decision_interval = 1
        configs.scheduler_type = "PPO"

    def tearDown(self):
        for name, value in self.old.items():
            setattr(configs, name, value)

    def test_action_mapping_rejects_negative_and_non_integer(self):
        self.assertEqual(
            [lower_method_for_action(i) for i in range(5)],
            [None, *LOWER_METHODS],
        )
        for invalid in (-1, 5, 1.0, True):
            with self.assertRaises(ValueError):
                lower_method_for_action(invalid)

    def test_legacy_and_anchor_modes_share_one_switch(self):
        configs.hl_action_mode = "lower_methods"
        self.assertEqual(get_hl_action_dim(configs), 3)
        self.assertEqual(
            get_hl_action_names(configs),
            ("HOLD", "PPO", "Greedy"),
        )
        self.assertEqual(
            [lower_method_for_action(i, configs) for i in range(3)],
            [None, "ppo_reschedule", "greedy_insertion"],
        )
        with self.assertRaises(ValueError):
            lower_method_for_action(3, configs)

        configs.hl_action_mode = "ppo_anchor_methods"
        self.assertEqual(get_hl_action_dim(configs), 5)
        self.assertEqual(
            get_hl_action_names(configs),
            ("HOLD", "PPO_00", "PPO_30", "PPO_60", "PPO_90"),
        )

    def test_lower_method_mask_tracks_only_greedy_candidates(self):
        class FakeOrchestrator:
            def __init__(self, slacks, greedy_candidates):
                self.buffer = [type("Job", (), {"slack": slack})() for slack in slacks]
                self.greedy_candidates = greedy_candidates

            def greedy_buffer_candidates(self, _t_now):
                return self.greedy_candidates

        configs.hl_action_mode = "lower_methods"
        with patch(
            "hl_gate_env.compute_buffer_slack_stats",
            side_effect=lambda jobs, **_kwargs: {"avg_slack": jobs[0].slack},
        ):
            no_candidates = get_hl_action_mask(
                FakeOrchestrator([0.0], []), 10.0, configs
            )
            negative_only = get_hl_action_mask(
                FakeOrchestrator([-1.0], [object()]), 10.0, configs
            )
            positive_only = get_hl_action_mask(
                FakeOrchestrator([1.0], []), 10.0, configs
            )
            mixed = get_hl_action_mask(
                FakeOrchestrator([-1.0, 1.0], [object()]), 10.0, configs
            )

        self.assertEqual(no_candidates.tolist(), [True, True, False])
        self.assertEqual(negative_only.tolist(), [True, True, True])
        self.assertEqual(positive_only.tolist(), [True, True, False])
        self.assertEqual(mixed.tolist(), [True, True, True])

        configs.hl_action_mode = "ppo_anchor_methods"
        anchor_mask = get_hl_action_mask(FakeOrchestrator([], []), 10.0, configs)
        self.assertEqual(anchor_mask.tolist(), [True] * 5)

    def test_masked_logits_remove_invalid_actions_from_distribution(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        masked_logits = mask_hl_action_logits(
            logits, np.asarray([True, False, True, False])
        )
        probabilities = torch.softmax(masked_logits, dim=-1)
        self.assertEqual(float(probabilities[0, 1]), 0.0)
        self.assertEqual(float(probabilities[0, 3]), 0.0)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)
        with self.assertRaisesRegex(ValueError, "at least one"):
            mask_hl_action_logits(logits, np.zeros(4, dtype=np.bool_))

    def test_vector_infos_preserve_partial_action_masks(self):
        masks = vector_action_masks_from_info(
            {
                "action_mask": np.asarray(
                    [[True, False, True, False], [False, False, False, False]]
                ),
                "_action_mask": np.asarray([True, False]),
            },
            num_envs=2,
            n_actions=4,
        )
        np.testing.assert_array_equal(
            masks,
            [[True, False, True, False], [True, True, True, True]],
        )

    def test_ppo_update_reuses_rollout_action_mask(self):
        model = HLPPOGateNet(obs_dim=8, n_actions=5, hidden=16, num_layers=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        observation = torch.zeros((1, 8), dtype=torch.float32)
        action = torch.tensor([2], dtype=torch.int64)
        action_mask = np.asarray([[True, False, True, False, False]])
        with torch.no_grad():
            logits, _ = model(observation)
            old_logp = torch.distributions.Categorical(
                logits=mask_hl_action_logits(logits, action_mask)
            ).log_prob(action).item()
        batch = {
            "states": observation.numpy(),
            "actions": action.numpy(),
            "action_masks": action_mask,
            "logps": np.asarray([old_logp], dtype=np.float32),
            "values": np.zeros(1, dtype=np.float32),
            "rewards": np.zeros(1, dtype=np.float32),
            "dones": np.ones(1, dtype=np.float32),
        }
        result = update_ppo(
            model,
            optimizer,
            torch.device("cpu"),
            batch,
            np.ones(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            clip_ratio=0.2,
            value_coef=0.5,
            entropy_coef=0.0,
            update_epochs=1,
            minibatch_size=1,
            max_grad_norm=1.0,
        )
        self.assertTrue(np.isfinite(result["loss"]))

        batch["actions"] = np.asarray([1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "excluded by its stored mask"):
            update_ppo(
                model,
                optimizer,
                torch.device("cpu"),
                batch,
                np.ones(1, dtype=np.float32),
                np.zeros(1, dtype=np.float32),
                clip_ratio=0.2,
                value_coef=0.5,
                entropy_coef=0.0,
                update_epochs=1,
                minibatch_size=1,
                max_grad_norm=1.0,
            )

    def test_composite_objective_uses_raw_cumulative_metrics(self):
        objective = compute_composite_objective(
            13258.0,
            4387.467,
            600824.9519,
            3138,
            454,
        )
        self.assertAlmostEqual(objective, 10645.3584519, places=6)

    def test_terminal_single_arrival_preserves_each_selected_method(self):
        cases = (
            (HOLD_ACTION, "PPO_00", 1, True, PPO_ANCHOR_RATIOS[0]),
            (1, "PPO_00", 1, False, PPO_ANCHOR_RATIOS[0]),
            (2, "PPO_30", 2, False, PPO_ANCHOR_RATIOS[1]),
            (3, "PPO_60", 3, False, PPO_ANCHOR_RATIOS[2]),
            (4, "PPO_90", 4, False, PPO_ANCHOR_RATIOS[3]),
        )
        for action, method, executed_action, forced, anchor_ratio in cases:
            env = object.__new__(HLGateEnv)
            env.hl_action_mode = "ppo_anchor_methods"
            env.t_now, env.t_next = 12.5, 13.5
            env.events_done, env.event_horizon = 0, 1
            env._prev_arrival_time = 0.0
            env._last_release_event_idx, env._last_release_td = 0, 0.0
            env._last_release_mk = 0.0
            env.baseline_event_td = []
            env.baseline_final_td, env.baseline_final_mk = 0.0, 0.0
            env.baseline_release_count = 0
            env.baseline_cadence, env.baseline_event_cadence = 1, 1
            env.all_job_due_dates = {}
            env.time_scale = 1.0
            env.orch = RecordingOrchestrator()
            env.release_count, env.agent_release_count = 0, 0
            env.steps_since_last_release = 0
            env.episode_tardiness = 0.0
            _, info, done = env._single_arrival_step(action)
            self.assertTrue(done)
            self.assertEqual(info["lower_method"], method)
            self.assertEqual(info["executed_action"], executed_action)
            self.assertEqual(info["forced_last_release"], forced)
            self.assertEqual(
                env.orch.calls,
                [(12.5, None, "ppo_reschedule", anchor_ratio)],
            )

    def test_nonterminal_hold_does_not_release(self):
        env = object.__new__(HLGateEnv)
        env.hl_action_mode = "ppo_anchor_methods"
        env.t_now, env.t_next = 12.5, 13.5
        env.events_done, env.event_horizon = 0, 2
        env._prev_arrival_time = 0.0
        env._last_release_event_idx, env._last_release_td = 0, 0.0
        env._last_release_mk = 0.0
        env.baseline_event_td = [0.0, 0.0]
        env.baseline_final_td, env.baseline_final_mk = 0.0, 0.0
        env.baseline_release_count = 0
        env.baseline_cadence, env.baseline_event_cadence = 1, 1
        env.all_job_due_dates = {}
        env.time_scale = 1.0
        env.orch = RecordingOrchestrator()
        env.release_count, env.agent_release_count = 0, 0
        env.steps_since_last_release = 0
        env.episode_tardiness = 0.0
        with patch.object(env, "_advance_to_next_arrival"):
            _, info, done = env._single_arrival_step(HOLD_ACTION)
        self.assertFalse(done)
        self.assertIsNone(info["lower_method"])
        self.assertEqual(info["executed_action"], HOLD_ACTION)
        self.assertFalse(info["forced_last_release"])
        self.assertEqual(env.orch.calls, [])
        self.assertEqual(env.orch.ticks, [12.5])
        self.assertEqual(env.release_count, 0)

    def test_step_td_uses_total_td_at_release_checkpoints(self):
        env = object.__new__(HLGateEnv)
        env.hl_action_mode = "ppo_anchor_methods"
        env.t_now, env.t_next = 12.5, 13.5
        env.events_done, env.event_horizon = 0, 3
        env._prev_arrival_time = 0.0
        env._last_release_event_idx, env._last_release_td = 0, 100.0
        env._last_release_mk = 100.0
        env.baseline_event_td = []
        env.baseline_final_td, env.baseline_final_mk = 0.0, 0.0
        env.baseline_release_count = 0
        env.baseline_cadence, env.baseline_event_cadence = 1, 1
        env.all_job_due_dates = {}
        env.time_scale = 1.0
        env.orch = RecordingOrchestrator()
        env.orch.total_td = 80.0
        env.release_count, env.agent_release_count = 0, 0
        env.steps_since_last_release = 0
        env.episode_tardiness = 0.0

        reward_config = {
            "hl_td_signal_source": "agent_only",
            "hl_td_credit_mode": "step_only",
            "hl_td_reward_coef": 1.0,
            "hl_stability_reward_coef": 0.0,
            "hl_buffer_penalty_coef": 0.0,
            "hl_mk_reward_coef": 0.0,
        }
        with patch.multiple(configs, **reward_config), patch.object(
            env, "_advance_to_next_arrival"
        ):
            reward, info, done = env._single_arrival_step(1)

        self.assertFalse(done)
        self.assertAlmostEqual(reward, 20.0)
        self.assertAlmostEqual(info["agent_last_release_td"], 100.0)
        self.assertAlmostEqual(info["agent_td_delta"], -20.0)
        self.assertAlmostEqual(env._last_release_td, 80.0)

        env.orch.total_td = 50.0
        with patch.multiple(configs, **reward_config), patch.object(
            env, "_advance_to_next_arrival"
        ):
            reward, info, done = env._single_arrival_step(2)

        self.assertFalse(done)
        self.assertAlmostEqual(reward, 30.0)
        self.assertAlmostEqual(info["agent_last_release_td"], 80.0)
        self.assertAlmostEqual(info["agent_td_delta"], -30.0)
        self.assertAlmostEqual(env._last_release_td, 50.0)

    def test_step_mk_uses_total_mk_at_release_checkpoints(self):
        env = object.__new__(HLGateEnv)
        env.hl_action_mode = "ppo_anchor_methods"
        env.t_now, env.t_next = 12.5, 13.5
        env.events_done, env.event_horizon = 0, 3
        env._prev_arrival_time = 0.0
        env._last_release_event_idx, env._last_release_td = 0, 0.0
        env._last_release_mk = 100.0
        env.baseline_event_td = []
        env.baseline_final_td, env.baseline_final_mk = 0.0, 0.0
        env.baseline_release_count = 0
        env.baseline_cadence, env.baseline_event_cadence = 1, 1
        env.all_job_due_dates = {}
        env.time_scale = 1.0
        env.orch = RecordingOrchestrator()
        env.orch.machine_free_time = np.array([80.0], dtype=float)
        env.release_count, env.agent_release_count = 0, 0
        env.steps_since_last_release = 0
        env.episode_tardiness = 0.0

        reward_config = {
            "hl_td_signal_source": "agent_only",
            "hl_td_credit_mode": "step_only",
            "hl_td_reward_coef": 0.0,
            "hl_stability_reward_coef": 0.0,
            "hl_buffer_penalty_coef": 0.0,
            "hl_mk_reward_coef": 1.0,
        }
        with patch.multiple(configs, **reward_config), patch.object(
            env, "_advance_to_next_arrival"
        ):
            reward, info, done = env._single_arrival_step(1)

        self.assertFalse(done)
        self.assertAlmostEqual(reward, 20.0)
        self.assertAlmostEqual(info["agent_last_release_mk"], 100.0)
        self.assertAlmostEqual(info["agent_mk_delta"], -20.0)
        self.assertAlmostEqual(env._last_release_mk, 80.0)

        env.orch.machine_free_time = np.array([50.0], dtype=float)
        with patch.multiple(configs, **reward_config), patch.object(
            env, "_advance_to_next_arrival"
        ):
            reward, info, done = env._single_arrival_step(2)

        self.assertFalse(done)
        self.assertAlmostEqual(reward, 30.0)
        self.assertAlmostEqual(info["agent_last_release_mk"], 80.0)
        self.assertAlmostEqual(info["agent_mk_delta"], -30.0)
        self.assertAlmostEqual(env._last_release_mk, 50.0)

    def test_start_time_deviation_uses_common_old_operations_only(self):
        before = [
            {"job": 0, "op": 0, "machine": 0, "start": 2.0, "end": 3.0},
            {"job": 0, "op": 1, "machine": 0, "start": 4.0, "end": 5.0},
            {"job": 1, "op": 0, "machine": 1, "start": 6.0, "end": 7.0},
            {"job": 2, "op": 0, "machine": 1, "start": 0.0, "end": 1.0},
        ]
        after = [
            {"job": 0, "op": 0, "machine": 0, "start": 3.0, "end": 4.0},
            {"job": 0, "op": 1, "machine": 0, "start": 2.0, "end": 3.0},
            {"job": 1, "op": 0, "machine": 2, "start": 6.5, "end": 7.5},
            {"job": 3, "op": 0, "machine": 1, "start": 8.0, "end": 9.0},
            {"job": 2, "op": 0, "machine": 1, "start": 1.0, "end": 2.0},
        ]

        metrics = compute_dynamic_stability_counts(before, after, sim_time=1.0)

        self.assertEqual(metrics["common_operation_count"], 3)
        self.assertAlmostEqual(metrics["abs_start_time_deviation"], 3.5)
        self.assertAlmostEqual(metrics["abs_start_time_deviation_mean"], 3.5 / 3.0)
        self.assertEqual(metrics["machine_change_count"], 1)
        self.assertAlmostEqual(compute_release_stability_cost(metrics), 2.1035)

    def test_dimensions_and_vector_collection_mask(self):
        self.assertEqual(get_hl_action_dim(configs), 5)
        model = HLPPOGateNet(obs_dim=8, n_actions=5)
        self.assertEqual(model.policy_head.out_features, 5)
        np.testing.assert_array_equal(
            is_release_action(np.array([0, 1, 2, 3, 4])),
            np.array([False, True, True, True, True]),
        )
        episode = collect_episode_batch_vectorized(
            OneStepVectorEnv(),
            np.zeros((1, 8), dtype=np.float32),
            model,
            torch.device("cpu"),
            action_masks=np.asarray([[True, False, True, False, False]]),
        )[0]
        self.assertEqual(len(episode["actions"]), 1)
        self.assertEqual(episode["episode_rel"], 1)
        self.assertIn(int(episode["actions"][0]), (0, 2))
        np.testing.assert_array_equal(
            episode["action_masks"], [[True, False, True, False, False]]
        )

    def test_initial_release_prior_is_split_across_lower_methods(self):
        model = HLPPOGateNet(
            obs_dim=8,
            n_actions=5,
            hidden=16,
            num_layers=1,
            initial_release_prob=0.25,
        )
        logits, _ = model(torch.zeros((1, 8), dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).detach().numpy()[0]
        np.testing.assert_allclose(probs, [0.75, 0.25 / 4.0, 0.25 / 4.0, 0.25 / 4.0, 0.25 / 4.0], atol=1e-6)

    def test_three_action_prior_and_old_checkpoint_rejection(self):
        configs.hl_action_mode = "lower_methods"
        model = HLPPOGateNet(obs_dim=8, n_actions=get_hl_action_dim(configs),
                             hidden=16, num_layers=1, initial_release_prob=0.5)
        logits, _ = model(torch.zeros((1, 8), dtype=torch.float32))
        np.testing.assert_allclose(torch.softmax(logits, dim=1).detach().numpy()[0],
                                   [0.5, 0.25, 0.25], atol=1e-6)
        old_model = HLPPOGateNet(obs_dim=8, n_actions=4, hidden=16, num_layers=1)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            model.load_state_dict(old_model.state_dict())

    def test_three_action_real_collection_and_optimizer_update(self):
        from train_hl_ppo_gate import collect_episode

        settings = {
            "hl_action_mode": "lower_methods",
            "hl_env_scenario": "baseline",
            "hl_gate_decision_interval": 1,
            "scheduler_type": "PPO",
            "ll_ppo_model_path": "trained_weights\\lower_level\\referencePPO.pth",
            "ll_rollout_k": 1,
            "ll_eval_action_selection": "greedy",
            "event_horizon": 3,
            "init_jobs": 0,
            "burst_size": 1,
        }
        with patch.multiple(configs, **settings):
            env = HLGateEnv(n_machines=5, event_horizon=3, init_jobs=0, burst_K=1)
            try:
                obs, _ = env.reset(seed=97, options={"needs_baseline": False})
                self.assertEqual(env.action_space.n, 3)
                model = HLPPOGateNet(obs_dim=len(obs), n_actions=3, hidden=16, num_layers=1)
                episode = collect_episode(env, model, torch.device("cpu"))
                self.assertEqual(episode["action_masks"].shape[1], 3)
                self.assertTrue(set(episode["actions"]).issubset({0, 1, 2}))
                self.assertEqual(env.orch.buffer, [])
                batch, advantages, returns, _ = merge_episode_batch([episode], 0.995, 0.98)
                update = update_ppo(
                    model, torch.optim.Adam(model.parameters(), lr=1e-4),
                    torch.device("cpu"), batch, advantages, returns,
                    clip_ratio=0.2, value_coef=0.05, entropy_coef=0.001,
                    update_epochs=1, minibatch_size=3, max_grad_norm=1.0,
                )
                self.assertTrue(np.isfinite(update["loss"]))
            finally:
                env.close()

    def test_real_env_step_and_one_optimizer_update(self):
        values = {
            "hl_action_mode": "ppo_anchor_methods",
            "hl_gate_decision_interval": 1,
            "scheduler_type": "PPO",
            "ll_ppo_model_path": "trained_weights\\lower_level\\referencePPO.pth",
            "ll_rollout_k": 1,
            "ll_eval_action_selection": "greedy",
            "event_horizon": 1,
            "init_jobs": 0,
            "burst_size": 1,
            "interarrival_mean": 1.0,
        }
        with patch.multiple(configs, **values):
            model = None
            optimizer = None
            expected_methods = ("PPO_00", *LOWER_METHODS)
            for action_value, expected_method in enumerate(expected_methods):
                env = HLGateEnv(n_machines=5, event_horizon=1, init_jobs=0, burst_K=1)
                try:
                    obs, _ = env.reset(seed=17 + action_value)
                    self.assertEqual(env.action_space.n, 5)
                    if model is None:
                        model = HLPPOGateNet(obs_dim=len(obs), n_actions=env.action_space.n, hidden=16, num_layers=1)
                        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                    logits, value = model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                    action = torch.tensor([action_value], dtype=torch.int64)
                    next_obs, reward, terminated, truncated, info = env.step(int(action.item()))
                    self.assertEqual(info["lower_method"], expected_method)
                    if action_value == HOLD_ACTION:
                        self.assertEqual(info["executed_action"], 1)
                        self.assertTrue(info["forced_last_release"])
                    self.assertTrue(terminated or truncated)
                    logp = torch.distributions.Categorical(logits=logits).log_prob(action)
                    episode = {
                        "states": np.asarray([obs], dtype=np.float32),
                        "actions": np.asarray([action_value], dtype=np.int64),
                        "logps": np.asarray([logp.item()], dtype=np.float32),
                        "values": np.asarray([value.item()], dtype=np.float32),
                        "rewards": np.asarray([reward], dtype=np.float32),
                        "dones": np.asarray([1.0], dtype=np.float32),
                        "td_rewards": np.asarray([info["reward_td_penalty"]], dtype=np.float32),
                        "episode_return": float(reward),
                        "episode_mk": float(info["episode_makespan"]),
                        "episode_td": float(info["episode_tardiness"]),
                        "episode_rel": int(info["release_count"]),
                        "reward_buffer": float(info["reward_buffer_penalty"]),
                        "reward_td": float(info["reward_td_penalty"]),
                        "reward_stability": float(info["reward_stability_penalty"]),
                        "reward_flush": float(info["reward_mk_penalty"]),
                        "release_bias_sum": 0.0,
                        "release_bias_count": 1,
                    }
                    batch, advantages, returns, _ = merge_episode_batch([episode], 0.99, 0.95)
                    update = update_ppo(
                        model, optimizer, torch.device("cpu"), batch, advantages, returns,
                        clip_ratio=0.2, value_coef=0.5, entropy_coef=0.0,
                        update_epochs=1, minibatch_size=1, max_grad_norm=1.0,
                    )
                    self.assertIn("loss", update)
                    self.assertEqual(len(next_obs), len(obs))
                finally:
                    env.close()

    def test_anchor_mode_validation(self):
        configs.scheduler_type = "SPT"
        with self.assertRaisesRegex(ValueError, "scheduler_type=PPO"):
            HLGateEnv(5)
        configs.scheduler_type = "PPO"
        configs.hl_gate_decision_interval = 2
        env = HLGateEnv(5)
        try:
            self.assertFalse(env._is_decision_event(1))
            self.assertTrue(env._is_decision_event(2))
            self.assertFalse(env._is_decision_event(3))
            self.assertTrue(env._is_decision_event(4))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
