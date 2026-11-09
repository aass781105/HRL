"""Shared rollout workers must resume the exact training trajectory after validation."""

import copy
import csv
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

with patch.object(sys, "argv", ["test_hl_worker_validation"]):
    import train_hl_ppo_gate as training

from model.hl_logical_env import LogicalSlotEnv
from model.hl_validation_worker import ValidationWorkerEnv, capture_runtime, restore_runtime


class ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (34,), np.float32)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, rank=0, scenario=None):
        self.scenario_slot = rank
        self.master_seed = 42 + rank * 100_000
        self.internal_episode_counter = 0
        self.resolved_hl_env_scenario = scenario or "training"
        self.limit = {"baseline": 1, "urgent": 2, "burst_cluster": 3}.get(scenario, 2)
        self.orch = SimpleNamespace(get_final_kpi_stats=lambda dates: {
            "makespan": float(100 + self.limit + self.instance_seed % 10),
            "tardiness": float(self.limit),
        })
        self.all_job_due_dates = {}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.master_seed = int(seed)
            self.internal_episode_counter = 0
        episode = self.internal_episode_counter
        self.instance_seed = self.master_seed + episode // 5
        if (options or {}).get("count_episode", True):
            self.internal_episode_counter += 1
        random.seed(self.instance_seed)
        np.random.seed(self.instance_seed)
        torch.manual_seed(self.instance_seed)
        self.rng = np.random.default_rng(self.instance_seed)
        self.step_index = 0
        self.release_abs_start_time_deviation = 0.
        self.release_pair_flip_count = self.release_machine_change_count = 0
        return self.observation(), {"action_mask": np.array([True, True, False])}

    def observation(self):
        state = np.zeros(34, dtype=np.float32)
        state[:4] = [self.scenario_slot, self.instance_seed, self.step_index, self.rng.random()]
        return state

    def step(self, action):
        self.step_index += 1
        random.random(), np.random.rand(), torch.rand(1)
        self.release_abs_start_time_deviation += 10.
        self.release_pair_flip_count += int(action == 2)
        return self.observation(), -float(action + 1), self.step_index >= self.limit, False, {
            "action_mask": np.array([True, True, True]), "event_id": self.step_index,
            "episode_makespan": float(100 + self.limit + self.instance_seed % 10),
            "episode_tardiness": float(self.limit), "release_count": self.step_index,
        }

    def training_debug(self):
        return (os.getpid(), self.master_seed, self.internal_episode_counter,
                self.step_index, copy.deepcopy(self.rng.bit_generator.state))


class ToyFactory:
    def __init__(self, config):
        self.config = config

    def __call__(self, *, scenario_override, decision_interval_override):
        if decision_interval_override != 1:
            raise AssertionError("Validation must decide every arrival")
        if self.config.greedy_relocation_candidates != 0 or self.config.greedy_relocation_passes != 0:
            raise AssertionError("Validation must use search 0/0")
        return ToyEnv(scenario=scenario_override)


def toy_metrics(env, seed, counts, info):
    mk = float(100 + env.limit + seed % 10)
    sc = .001 * env.release_abs_start_time_deviation + .1 * env.release_pair_flip_count
    return {
        "Scenario": env.resolved_hl_env_scenario, "Seed": seed, "Makespan": mk,
        "Tardiness": float(env.limit), "Stability_Cost": sc,
        "OBJ": .25 * (mk + env.limit) + .5 * sc, "Release_Count": info["release_count"],
        **{name + "_Count": int(value) for name, value in zip(("HOLD", "PPO", "Greedy"), counts)},
        "Worker_PID": os.getpid(),
    }


class ToyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([0., .2, .4]))
        self.value = torch.nn.Parameter(torch.zeros(()))

    def forward(self, observations):
        zeros = observations[:, :1] * 0
        return self.bias + zeros, self.value + zeros[:, 0]


def configuration():
    return SimpleNamespace(
        hl_env_scenario="mixed_base_urgent_burst", hl_action_mode="lower_methods",
        hl_ppo_validation_scenarios=["baseline", "urgent", "burst_cluster"],
        hl_ppo_validation_seeds=[999, 1000, 1001],
        hl_ppo_validation_greedy_candidates=0, hl_ppo_validation_greedy_passes=0,
        hl_ppo_train_seed=42, hl_ppo_updates=200, hl_ppo_instance_episodes=5,
        hl_ppo_num_envs=30, greedy_variant="greedy_swap", greedy_swap_candidates=0,
        greedy_swap_passes=0, hl_obj_stability_coef=.5, hl_obj_performance_coef=.5,
    )


def worker_factory(rank, config, logical_slots):
    base = ToyEnv(rank)
    if logical_slots:
        base = LogicalSlotEnv(base, rank, logical_slots, 42)
    return ValidationWorkerEnv(base, rank, ToyFactory(config), toy_metrics, config)


class SharedWorkerValidationTests(unittest.TestCase):
    def check_workers(self, worker_count, asynchronous=False, logical_slots=0):
        config = configuration()
        vector_cls = gym.vector.AsyncVectorEnv if asynchronous else gym.vector.SyncVectorEnv
        kwargs = {"autoreset_mode": gym.vector.AutoresetMode.DISABLED}
        if asynchronous:
            kwargs["context"] = "spawn"
        envs = vector_cls([
            lambda rank=rank: worker_factory(rank, config, logical_slots)
            for rank in range(worker_count)
        ], **kwargs)
        model = ToyPolicy()
        try:
            if logical_slots and logical_slots % worker_count:
                envs.reset(options={"logical_env_offset": 0})
            options = {"logical_env_offset": worker_count} if logical_slots else None
            states, infos = envs.reset(options=options)
            before_states = states.copy()
            before_masks = training.vector_action_masks_from_info(infos, worker_count, 3)
            before_debug = envs.call("training_debug")
            pids = tuple(process.pid for process in envs.processes) if asynchronous else ()
            weights = {key: value.clone() for key, value in model.state_dict().items()}
            saved = capture_runtime(config)
            with patch.object(training, "configs", config):
                summary, cases, after_states, after_masks = training.validate_greedy_in_workers(
                    envs, model, torch.device("cpu"))
            self.assertEqual(len(cases), 9)
            self.assertEqual({(r["Scenario"], r["Seed"]) for r in cases}, {
                (scenario, seed) for scenario in config.hl_ppo_validation_scenarios
                for seed in config.hl_ppo_validation_seeds})
            self.assertEqual(envs.call("training_debug"), before_debug)
            np.testing.assert_array_equal(after_states, before_states)
            np.testing.assert_array_equal(after_masks, before_masks)
            self.assertEqual(vars(config), saved["config"])
            self.assertEqual(random.getstate(), saved["python"])
            np.testing.assert_array_equal(np.random.get_state()[1], saved["numpy"][1])
            torch.testing.assert_close(torch.get_rng_state(), saved["torch"], rtol=0, atol=0)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
            if asynchronous:
                self.assertEqual(tuple(process.pid for process in envs.processes), pids)
                self.assertTrue({r["Worker_PID"] for r in cases} <= set(pids))
            self.assertAlmostEqual(summary["OBJ"], np.mean([r["OBJ"] for r in cases]))
            for action in ("HOLD", "PPO", "Greedy"):
                field = f"{action}_Count"
                self.assertAlmostEqual(summary[field], np.mean([row[field] for row in cases]))
            self.assertEqual([r["Greedy_Count"] for r in cases[:3]], [0, 0, 0])
            for row in cases:
                self.assertEqual(row["HOLD_Count"] + row["PPO_Count"] + row["Greedy_Count"],
                                 {"baseline": 1, "urgent": 2, "burst_cluster": 3}[row["Scenario"]])
        finally:
            envs.close()

    def test_fifteen_workers_nine_cases_and_six_idle(self):
        self.check_workers(15)

    def test_logical_slots_and_multiple_validation_waves(self):
        self.check_workers(3, logical_slots=6)

    def test_spawn_reuses_process_ids_and_restores_training(self):
        self.check_workers(3, asynchronous=True, logical_slots=6)

    def test_partial_logical_wave_restores_its_idle_worker_after_validation(self):
        self.check_workers(11, logical_slots=21)

    def test_partial_spawn_wave_restores_training_after_validation(self):
        self.check_workers(3, asynchronous=True, logical_slots=5)

    def test_training_error_restores_original_env(self):
        config = configuration()
        env = worker_factory(0, config, 0)
        try:
            before, _ = env.reset()
            debug = env.get_wrapper_attr("training_debug")()
            def fail(**kwargs):
                raise RuntimeError("validation construction failed")
            env.validation_factory = fail
            with self.assertRaisesRegex(RuntimeError, "construction failed"):
                env.begin_validation([("baseline", 999)], {"greedy_swap_candidates": 50})
            restored, _ = env.reset(options={"restore_training": True})
            np.testing.assert_array_equal(restored, before)
            self.assertEqual(env.get_wrapper_attr("training_debug")(), debug)
            self.assertEqual(config.greedy_swap_candidates, 0)
        finally:
            env.close()

    def _check_training_weights_with_and_without_validation(self, logical_slots=6, parallel=3):
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                results = []
                for interval in (0, 1):
                    settings = {
                        **vars(configuration()), "device": "cpu", "hl_ppo_updates": 2,
                        "hl_ppo_num_envs": logical_slots, "hl_ppo_max_parallel_envs": parallel,
                        "hl_ppo_use_async_envs": False, "hl_ppo_update_epochs": 1,
                        "hl_ppo_minibatch_size": 8, "hl_ppo_validate_every": interval,
                        "hl_ppo_same_problem_eval_every": 0, "hl_ppo_name": f"validation_test_{interval}",
                    }
                    def build(scenario_slot=0, scenario_override=None, decision_interval_override=None):
                        return ToyEnv(scenario_slot, scenario_override)
                    with patch.dict(vars(training.configs), settings), \
                         patch.object(training, "build_env", side_effect=build), \
                         patch.object(training, "HLPPOGateNet", side_effect=lambda **kwargs: ToyPolicy()), \
                         patch.object(training, "high_level_log_dir", return_value=directory), \
                         patch.object(training, "high_level_plot_dir", return_value=directory), \
                         patch.object(training, "high_level_weight_dir", return_value=directory):
                        training.train_hl_ppo_gate()
                    weights = torch.load(f"validation_test_{interval}.pth", weights_only=True)
                    last = torch.load(f"validation_test_{interval}_last.pth", weights_only=True)
                    for key in weights:
                        torch.testing.assert_close(last[key], weights[key], rtol=0, atol=0)
                    metadata = json.loads(Path(f"validation_test_{interval}_checkpoints.json").read_text())
                    self.assertEqual(metadata["Last"]["Update"], 2)
                    if interval:
                        self.assertTrue(Path(f"validation_test_{interval}_best_val.pth").exists())
                        self.assertEqual(metadata["Best_Validation"]["Update"], 1)
                    else:
                        self.assertFalse(Path(f"validation_test_{interval}_best_val.pth").exists())
                        self.assertIsNone(metadata["Best_Validation"])
                    with Path(f"train_log_validation_test_{interval}.csv").open(newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    results.append((weights, rows))
                for key in results[0][0]:
                    torch.testing.assert_close(results[0][0][key], results[1][0][key], rtol=0, atol=0)
                fields = ("Return", "Loss", "Policy_Loss", "Value_Loss", "Entropy", "OBJ",
                          "HOLD_Count", "PPO_Count", "Greedy_Count")
                for left, right in zip(results[0][1], results[1][1]):
                    self.assertEqual({k: left[k] for k in fields}, {k: right[k] for k in fields})
                with Path("val_case_log_validation_test_1.csv").open(newline="") as handle:
                    case_rows = list(csv.DictReader(handle))
                    self.assertEqual(len(case_rows), 18)
                with Path("val_log_validation_test_1.csv").open(newline="") as handle:
                    for row in csv.DictReader(handle):
                        cases = [case for case in case_rows if case["Update"] == row["Update"]]
                        for action in ("HOLD", "PPO", "Greedy"):
                            field = f"{action}_Count"
                            self.assertAlmostEqual(float(row[field]),
                                                   np.mean([float(case[field]) for case in cases]))
            finally:
                os.chdir(original_cwd)

    def test_same_training_weights_with_and_without_validation(self):
        self._check_training_weights_with_and_without_validation()

    def test_partial_21_11_training_weights_unchanged_by_validation(self):
        self._check_training_weights_with_and_without_validation(logical_slots=21, parallel=11)


if __name__ == "__main__":
    unittest.main()
