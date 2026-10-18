import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with patch.object(sys, "argv", [sys.argv[0]]):
    from model.hl_logical_env import LogicalSlotEnv, parallel_env_count
    from params import configs
    from train_hl_ppo_gate import (
        collect_episode_batch_waves,
        collect_episode_batch_vectorized,
        merge_episode_batch,
        update_ppo,
        vector_action_masks_from_info,
        train_hl_ppo_gate,
    )


class CounterEnv(gym.Env):
    """Small deterministic environment implementing HLGateEnv's reset contract."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, slot=0):
        self.scenario_slot = slot
        self.master_seed = 42 + slot * 100_000
        self.internal_episode_counter = 0
        self.limit = 1

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.master_seed = seed
            self.internal_episode_counter = 0
        index = self.internal_episode_counter
        self.instance_seed = self.master_seed + index // 10
        self.scenario = (self.scenario_slot + index // 10) % 3
        self.limit = self.scenario + 1
        self.step_index = 0
        self.state = np.zeros(8, dtype=np.float32)
        self.state[:3] = [self.scenario_slot, self.instance_seed, index // 10]
        if (options or {}).get("count_episode", True):
            self.internal_episode_counter += 1
        return self.state.copy(), {
            "instance_seed": self.instance_seed,
            "scenario": self.scenario,
            "action_mask": np.array([True, False, False]),
        }

    def step(self, action):
        self.step_index += 1
        done = self.step_index >= self.limit
        return self.state.copy(), -float(self.scenario_slot + 1), done, False, {
            "event_id": self.step_index,
            "episode_makespan": float(self.scenario_slot + 1),
            "episode_tardiness": float(self.scenario),
            "action_mask": np.array([True, False, False]),
        }


class FixedPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))
        self.value = torch.nn.Parameter(torch.zeros(()))

    def forward(self, obs):
        zeros = obs[:, :1] * 0.0
        return self.bias + zeros, self.value + zeros[:, 0]


def counter_slot(rank, logical_num_envs):
    return LogicalSlotEnv(CounterEnv(rank), rank, logical_num_envs, 42)


class LogicalRolloutTests(unittest.TestCase):
    def setUp(self):
        self.mode = configs.hl_action_mode
        configs.hl_action_mode = "lower_methods"

    def tearDown(self):
        configs.hl_action_mode = self.mode

    def test_parallel_limit_and_divisibility(self):
        self.assertEqual(parallel_env_count(30, 15), 15)
        self.assertEqual(parallel_env_count(15, 0), 15)
        self.assertEqual(parallel_env_count(2, 15), 2)
        for count, limit in [(0, 15), (30, -1), (24, 15)]:
            with self.assertRaises(ValueError):
                parallel_env_count(count, limit)

    def test_thirty_slots_reuse_instance_for_ten_episodes(self):
        workers = [counter_slot(rank, 30) for rank in range(15)]
        for episode_index in range(11):
            seeds = []
            scenarios = []
            for offset in (0, 15):
                for rank, worker in enumerate(workers):
                    state, info = worker.reset(options={"logical_env_offset": offset})
                    slot = rank + offset
                    self.assertEqual(info["logical_env_id"], slot)
                    self.assertEqual(info["logical_episode_index"], episode_index)
                    self.assertEqual(info["instance_seed"], 42 + slot * 100_000 + episode_index // 10)
                    seeds.append(info["instance_seed"])
                    scenarios.append(info["scenario"])
            self.assertEqual(len(set(seeds)), 30)
            self.assertEqual([scenarios.count(i) for i in range(3)], [10, 10, 10])

    def test_partial_uncounted_reset_preserves_active_wave(self):
        env = counter_slot(0, 30)
        env.reset(options={"logical_env_offset": 15})
        _, info = env.reset(options={"count_episode": False})
        self.assertEqual(info["logical_env_id"], 15)
        self.assertEqual(env._episode_counters, {15: 1})
        _, info = env.reset(options={"logical_env_offset": 0})
        self.assertEqual(info["logical_episode_index"], 0)
        with self.assertRaises(ValueError):
            env.reset(options={"logical_env_offset": 30})

    def _assert_matches_simultaneous_collection(self, asynchronous=False):
        model = FixedPolicy()
        vector_cls = gym.vector.AsyncVectorEnv if asynchronous else gym.vector.SyncVectorEnv
        kwargs = {"autoreset_mode": gym.vector.AutoresetMode.DISABLED}
        if asynchronous:
            kwargs["context"] = "spawn"
        workers = vector_cls([lambda rank=rank: counter_slot(rank, 6) for rank in range(3)], **kwargs)
        direct = gym.vector.SyncVectorEnv([lambda rank=rank: CounterEnv(rank) for rank in range(6)], autoreset_mode=gym.vector.AutoresetMode.DISABLED)
        try:
            states, infos = workers.reset(options={"logical_env_offset": 0})
            masks = vector_action_masks_from_info(infos, 3, 3)
            before = {name: value.clone() for name, value in model.state_dict().items()}
            for update_index in range(11):
                episodes, states, masks, _, _ = collect_episode_batch_waves(workers, states, model, torch.device("cpu"), masks, 6)
                direct_states, direct_infos = direct.reset()
                direct_masks = vector_action_masks_from_info(direct_infos, 6, 3)
                simultaneous = collect_episode_batch_vectorized(direct, direct_states, model, torch.device("cpu"), direct_masks)
                self.assertEqual(len(episodes), 6)
                for slot, (actual, expected) in enumerate(zip(episodes, simultaneous)):
                    for field in ("states", "actions", "action_masks", "rewards", "logps", "values", "dones"):
                        np.testing.assert_array_equal(actual[field], expected[field])
                    self.assertEqual(int(actual["states"][0, 0]), slot)
                    self.assertEqual(int(actual["states"][0, 2]), update_index // 10)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            batched, adv, ret, summary = merge_episode_batch(episodes, 0.995, 0.98)
            expected_batch, expected_adv, expected_ret, _ = merge_episode_batch(simultaneous, 0.995, 0.98)
            np.testing.assert_array_equal(adv, expected_adv)
            np.testing.assert_array_equal(ret, expected_ret)
            expected_mean_return = -float(np.mean([
                (slot + 1) * ((slot + update_index // 10) % 3 + 1)
                for slot in range(6)
            ]))
            self.assertAlmostEqual(summary["episode_return"], expected_mean_return, places=5)
            for field in batched:
                np.testing.assert_array_equal(batched[field], expected_batch[field])
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            with patch("train_hl_ppo_gate.update_ppo", wraps=update_ppo) as update:
                update(model, optimizer, torch.device("cpu"), batched, adv, ret, 0.2, 0.05, 0.002, 1, 8, 1.0)
                self.assertEqual(update.call_count, 1)
        finally:
            workers.close()
            direct.close()

    def test_two_waves_match_six_simultaneous_envs(self):
        self._assert_matches_simultaneous_collection()

    def test_spawn_workers_keep_independent_slot_counters(self):
        self._assert_matches_simultaneous_collection(asynchronous=True)

    def test_single_wave_preserves_original_collection(self):
        envs = gym.vector.SyncVectorEnv([lambda: CounterEnv()], autoreset_mode=gym.vector.AutoresetMode.DISABLED)
        try:
            states, infos = envs.reset()
            masks = vector_action_masks_from_info(infos, 1, 3)
            episodes, states, _, _, _ = collect_episode_batch_waves(envs, states, FixedPolicy(), torch.device("cpu"), masks, 1)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(int(states[0, 1]), 42)
            self.assertEqual(envs.envs[0].internal_episode_counter, 2)
        finally:
            envs.close()

    def test_training_loop_merges_both_waves_before_each_update(self):
        events = []

        def collect(*args, **kwargs):
            events.append(("collect", int(args[1][0, 0])))
            return collect_episode_batch_vectorized(*args, **kwargs)

        def update(**kwargs):
            self.assertEqual(set(kwargs["batch"]["states"][:, 0]), set(range(6)))
            events.append(("update", kwargs["entropy_coef"]))
            return update_ppo(**kwargs)

        settings = {
            "device": "cpu", "hl_ppo_updates": 2, "hl_ppo_num_envs": 6,
            "hl_ppo_max_parallel_envs": 3, "hl_ppo_use_async_envs": False,
            "hl_ppo_minibatch_size": 8, "hl_ppo_update_epochs": 1,
            "hl_ppo_instance_episodes": 10, "hl_ppo_validate_every": 0,
            "hl_ppo_same_problem_eval_every": 0, "hl_ppo_name": "wave_test",
            "hl_ppo_entropy_decay": True, "hl_ppo_entropy_coef": 0.0075,
            "hl_ppo_entropy_end": 0.002,
        }
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch.dict(vars(configs), settings), \
                     patch("train_hl_ppo_gate.build_env", side_effect=lambda scenario_slot: CounterEnv(scenario_slot)), \
                     patch("train_hl_ppo_gate.HLPPOGateNet", side_effect=lambda **kwargs: FixedPolicy()), \
                     patch("train_hl_ppo_gate.collect_episode_batch_vectorized", side_effect=collect), \
                     patch("train_hl_ppo_gate.merge_episode_batch", wraps=merge_episode_batch) as merge, \
                     patch("train_hl_ppo_gate.update_ppo", side_effect=update) as updater, \
                     patch("train_hl_ppo_gate.high_level_log_dir", return_value=directory), \
                     patch("train_hl_ppo_gate.high_level_plot_dir", return_value=directory), \
                     patch("train_hl_ppo_gate.high_level_weight_dir", return_value=directory):
                    train_hl_ppo_gate()
                    self.assertEqual(updater.call_count, 2)
                    self.assertEqual(merge.call_count, 2)
                    self.assertTrue(all(len(call.args[0]) == 6 for call in merge.call_args_list))
                self.assertEqual(events, [
                    ("collect", 0), ("collect", 3), ("update", 0.0075),
                    ("collect", 0), ("collect", 3), ("update", 0.002),
                ])
                with Path("train_log_wave_test.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([int(row["Update"]) for row in rows], [1, 2])
                self.assertIn("Greedy_Count", rows[0])
                self.assertNotIn("App_Count", rows[0])
                self.assertTrue(Path("wave_test.pth").is_file())
                metadata = Path("time_wave_test.txt").read_text()
                for line in ("hl_ppo_num_envs=6", "hl_ppo_max_parallel_envs=3", "hl_ppo_rollout_waves=2", "hl_ppo_instance_episodes=10"):
                    self.assertIn(line, metadata)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
