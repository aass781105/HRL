"""Check baseline-only sensitivity YAMLs and reward/OBJ alignment."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

with patch.object(sys, "argv", [sys.argv[0]]):
    from hl_gate_env import HLGateEnv, get_hl_action_dim
    from hrl_main import compute_composite_objective
    from params import configs
    from stability_metrics import get_objective_component_weights
    from train_hl_ppo_gate import (
        compute_objective_weighted_components,
        compute_training_objective,
        stability_reward_components,
    )


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "yaml_config"
GROUPS = ((100, 0), (70, 30), (50, 50), (30, 70), (0, 100))


def read_config(s, p):
    path = CONFIG_DIR / f"HLPPO_baseline_S{s:03d}_P{p:03d}.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class SensitivityConfigTests(unittest.TestCase):
    def test_only_ratios_reward_coefficients_and_names_differ(self):
        changing = {
            "hl_obj_stability_coef", "hl_obj_performance_coef",
            "hl_td_reward_coef", "hl_mk_reward_coef", "hl_stability_reward_coef",
            "hl_buffer_penalty_coef",
            "hl_ppo_name", "hl_ppo_model_path",
        }
        reference = read_config(50, 50)
        for s, p in GROUPS:
            values = read_config(s, p)
            self.assertEqual({k: v for k, v in values.items() if k not in changing},
                             {k: v for k, v in reference.items() if k not in changing})
            self.assertEqual(values["hl_env_scenario"], "baseline")
            self.assertAlmostEqual(values["hl_buffer_penalty_coef"], 0.01 * p / 100)
            self.assertEqual((values["greedy_swap_candidates"], values["greedy_swap_passes"]), (0, 0))
            self.assertEqual(values["hl_ppo_updates"], 300)
            self.assertEqual(values["hl_ppo_num_envs"], 10)
            self.assertNotIn("hl_ppo_max_parallel_envs", values)
            self.assertEqual(values["hl_ppo_instance_episodes"], 10)
            self.assertEqual(values["hl_ppo_gamma"], 0.995)
            self.assertEqual(values["hl_ppo_name"], f"HLPPO_baseline_S{s:03d}_P{p:03d}_bufP")
            self.assertTrue(values["hl_ppo_model_path"].endswith(values["hl_ppo_name"] + ".pth"))
            mean_pt = (values["low"] + values["high"]) / 2.0
            self.assertAlmostEqual(values["hl_stability_reward_coef"], 0.01 * s / 100)
            self.assertAlmostEqual(values["hl_td_reward_coef"] / mean_pt, 0.01 * 0.5 * p / 100)
            self.assertAlmostEqual(values["hl_mk_reward_coef"] / mean_pt, 0.01 * 0.5 * p / 100)

    def test_buffer_zero_control_only_changes_buffer_and_output_names(self):
        values = yaml.safe_load((CONFIG_DIR / "HLPPO_baseline_S050_P050_buf0.yml").read_text(encoding="utf-8"))
        reference = read_config(50, 50)
        allowed = {"hl_buffer_penalty_coef", "hl_ppo_name", "hl_ppo_model_path"}
        self.assertEqual({k: v for k, v in values.items() if k not in allowed},
                         {k: v for k, v in reference.items() if k not in allowed})
        self.assertEqual(values["hl_buffer_penalty_coef"], 0.0)
        self.assertEqual(values["hl_ppo_name"], "HLPPO_baseline_S050_P050_buf0")
        self.assertTrue(values["hl_ppo_model_path"].endswith(values["hl_ppo_name"] + ".pth"))
        self.assertNotEqual(values["hl_ppo_model_path"], reference["hl_ppo_model_path"])

    def test_buffer_reward_scales_linearly_and_zero_disables_it(self):
        reference_reward = None
        for ratio in (1.0, 0.7, 0.5, 0.3, 0.0):
            values = read_config(50, 50)
            values.update(event_horizon=6, init_jobs=0, hl_gate_decision_interval=1,
                          hl_buffer_penalty_coef=0.01 * ratio)
            with self.subTest(ratio=ratio), patch.dict(vars(configs), values):
                env = HLGateEnv(n_machines=5, event_horizon=6, init_jobs=0, burst_K=1)
                try:
                    env.reset(seed=797, options={"needs_baseline": False})
                    env.step(0)
                    self.assertTrue(env.orch.buffer)
                    for job in env.orch.buffer:
                        job.meta["due_date"] = -100.0
                    _, _, done, _, info = env.step(0)
                    self.assertFalse(done)
                    reward = info["reward_buffer_penalty"]
                    if reference_reward is None:
                        reference_reward = reward
                        self.assertLess(reference_reward, 0.0)
                    self.assertAlmostEqual(reward, reference_reward * ratio, places=7)
                finally:
                    env.close()

    def test_training_validation_and_reward_components_agree(self):
        raw_stability = np.asarray([10000.0, 20.0, 4.0])
        for s, p in GROUPS:
            with self.subTest(s=s, p=p), patch.dict(vars(configs), read_config(s, p)):
                self.assertEqual(get_hl_action_dim(configs), 3)
                expected = (s / 100) * 20.0 + (p / 100) * 750.0
                self.assertAlmostEqual(compute_composite_objective(1200, 300, *raw_stability), expected)
                self.assertAlmostEqual(compute_training_objective(1200, 300, raw_stability), expected, places=4)
                weighted = compute_objective_weighted_components(1200, 300, raw_stability)
                self.assertAlmostEqual(float(sum(weighted)), expected, places=4)
                rewards = stability_reward_components(raw_stability)
                self.assertAlmostEqual(float(sum(rewards)), -0.01 * (s / 100) * 20.0, places=6)

    def test_defaults_preserve_original_objective(self):
        self.assertEqual(get_objective_component_weights(SimpleNamespace()),
                         (0.5, 0.5, 0.001, 0.1, 2.0))

    def test_invalid_objective_coefficients_are_rejected(self):
        for s, p in ((-1, 1), (math.nan, 1), (1, math.inf), (0, 0)):
            with self.assertRaises(ValueError):
                get_objective_component_weights(SimpleNamespace(
                    hl_obj_stability_coef=s, hl_obj_performance_coef=p))

    def test_real_episode_reward_matches_weighted_cost_up_to_initial_constant(self):
        groups = [(s, p, read_config(s, p)) for s, p in GROUPS]
        control = yaml.safe_load((CONFIG_DIR / "HLPPO_baseline_S050_P050_buf0.yml").read_text(encoding="utf-8"))
        groups.append((50, 50, control))
        for s, p, values in groups:
            values.update(event_horizon=3, init_jobs=0)
            with self.subTest(s=s, p=p), patch.dict(vars(configs), values):
                env = HLGateEnv(n_machines=5, event_horizon=3, init_jobs=0, burst_K=1)
                try:
                    env.reset(seed=797, options={"needs_baseline": False})
                    initial_td = float(env._last_release_td)
                    initial_mk = float(env._last_release_mk)
                    total_reward = 0.0
                    total_buffer_reward = 0.0
                    for action in (1, 0, 1):
                        _, reward, done, _, info = env.step(action)
                        total_reward += reward
                        total_buffer_reward += info["reward_buffer_penalty"]
                        self.assertLessEqual(info["reward_buffer_penalty"], 0.0)
                    self.assertTrue(done)
                    self.assertFalse(env.orch.buffer)
                    final = env.orch.get_final_kpi_stats(env.all_job_due_dates)
                    delta_performance = 0.5 * (
                        final["makespan"] - initial_mk + final["tardiness"] - initial_td)
                    expected = -0.01 * ((s / 100) * env.release_stability_cost_total
                                        + (p / 100) * delta_performance)
                    self.assertAlmostEqual(total_reward, expected + total_buffer_reward, places=5)
                    if values["hl_buffer_penalty_coef"] == 0.0:
                        self.assertEqual(total_buffer_reward, 0.0)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
