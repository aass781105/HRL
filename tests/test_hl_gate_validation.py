"""Held-out validation must cover fixed cases without perturbing training."""

import copy
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

with patch.object(sys, "argv", ["test_hl_gate_validation"]):
    import train_hl_ppo_gate as training


def configuration():
    return SimpleNamespace(
        hl_env_scenario="mixed_base_urgent_burst", hl_action_mode="lower_methods",
        hl_ppo_validation_scenarios=["baseline", "urgent", "burst_cluster"],
        hl_ppo_validation_seeds=[999, 1000, 1001],
        hl_ppo_validation_greedy_candidates=0, hl_ppo_validation_greedy_passes=0,
        hl_ppo_train_seed=42, hl_ppo_updates=200, hl_ppo_instance_episodes=5,
        hl_ppo_num_envs=15, hl_obj_stability_coef=.5, hl_obj_performance_coef=.5,
        greedy_variant="greedy_swap", greedy_swap_candidates=0, greedy_swap_passes=0,
    )


class FixedPolicy(torch.nn.Module):
    def forward(self, state):
        return torch.tensor([[0., 1., 2.]]), torch.tensor([0.])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration()
        self.config_patch = patch.object(training, "configs", self.config)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def test_nine_fixed_cases_and_disjoint_training_seeds(self):
        plan = training.validation_case_plan()
        self.assertEqual(len(plan), 9)
        self.assertEqual(set(plan), {(s, seed) for s in self.config.hl_ppo_validation_scenarios
                                    for seed in self.config.hl_ppo_validation_seeds})
        self.config.hl_ppo_validation_seeds = [42]
        with self.assertRaisesRegex(ValueError, "overlap"):
            training.validation_case_plan()

    def test_due_date_validation_honors_interval_one_override(self):
        self.config.n_m = 5
        self.config.scheduler_type = "PPO"
        self.config.interarrival_mean = 25
        self.config.burst_size = 1
        self.config.event_horizon = 160
        self.config.hl_due_date_change_count = 40
        self.config.hl_gate_decision_interval = 2
        with patch.object(training, "HLGateEnv") as env:
            training.build_env()
            self.assertIsNone(env.call_args.kwargs["decision_interval_override"])
            training.build_env(decision_interval_override=1)
            self.assertEqual(env.call_args.kwargs["decision_interval_override"], 1)
        self.assertEqual(self.config.hl_gate_decision_interval, 2)

    def test_duplicate_cases_rejected_and_legacy_seed_supported(self):
        self.config.hl_ppo_validation_seeds = [999, 999]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            training.validation_case_plan()
        self.config.hl_ppo_validation_seeds = None
        self.config.hl_ppo_validation_scenarios = None
        self.assertEqual(training.validation_case_plan(777),
                         (("baseline", 777), ("urgent", 777), ("burst_cluster", 777)))

    def test_session_restores_rng_config_and_model_on_failure(self):
        model = FixedPolicy()
        before = copy.deepcopy(vars(self.config))
        python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        expected = (random.random(), np.random.rand(), torch.rand(1).item())
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        with self.assertRaisesRegex(RuntimeError, "case failed"):
            with training.validation_session(model):
                self.assertFalse(model.training)
                self.assertEqual(self.config.greedy_relocation_candidates, 0)
                self.assertEqual(self.config.greedy_relocation_passes, 0)
                random.random(), np.random.rand(), torch.rand(1)
                self.config.hl_ppo_instance_episodes = 999
                raise RuntimeError("case failed")
        self.assertTrue(model.training)
        self.assertEqual(vars(self.config), before)
        self.assertEqual((random.random(), np.random.rand(), torch.rand(1).item()), expected)

    def test_nine_case_aggregation(self):
        def case(model, device, seed, scenario_override):
            self.assertFalse(model.training)
            return {"Scenario": scenario_override, "Seed": seed, "Makespan": 100.,
                    "Tardiness": 20., "Release_Count": 2, "Stability_Cost": 6., "OBJ": 33.,
                    "HOLD_Count": seed - 999, "PPO_Count": 2, "Greedy_Count": 3}

        model = FixedPolicy()
        with patch.object(training, "_validate_one_greedy", side_effect=case) as evaluate:
            summary, cases = training.validate_greedy_details(model, torch.device("cpu"))
        self.assertEqual(evaluate.call_count, 9)
        self.assertEqual(len(cases), 9)
        self.assertEqual(summary["OBJ"], 33.)
        self.assertEqual(summary["Stability_Cost"], 6.)
        self.assertEqual(summary["HOLD_Count"], 1.)
        self.assertEqual(summary["PPO_Count"], 2.)
        self.assertEqual(summary["Greedy_Count"], 3.)
        self.assertTrue(model.training)

    def test_empty_cases_and_incomplete_search_overrides_rejected(self):
        self.config.hl_ppo_validation_seeds = []
        with self.assertRaisesRegex(ValueError, "empty"):
            training.validation_case_plan()
        self.config.hl_ppo_validation_greedy_passes = None
        with self.assertRaisesRegex(ValueError, "both"):
            with training.validation_session(FixedPolicy()):
                self.fail("Invalid search options must not enter validation")

    def test_original_three_value_validation_interface(self):
        summary = {"Makespan": 100., "Tardiness": 20., "Release_Count": 2.3}
        with patch.object(training, "validate_greedy_details", return_value=(summary, [])):
            self.assertEqual(training.validate_greedy(FixedPolicy(), torch.device("cpu")), (100., 20., 2))

    def test_env_closed_when_reset_fails(self):
        env = SimpleNamespace(reset=Mock(side_effect=RuntimeError("reset failed")), close=Mock())
        with patch.object(training, "build_env", return_value=env), \
             self.assertRaisesRegex(RuntimeError, "reset failed"):
            training._validate_one_greedy(FixedPolicy(), torch.device("cpu"), 999, "baseline")
        env.close.assert_called_once()

    def test_per_arrival_greedy_mask_metrics_and_env_cleanup(self):
        class FakeEnv:
            def __init__(self):
                self.orch = SimpleNamespace(get_final_kpi_stats=lambda dates: {"makespan": 100., "tardiness": 20.})
                self.all_job_due_dates = {}
                self.resolved_hl_env_scenario = "urgent"
                self.release_abs_start_time_deviation = 1000.
                self.release_pair_flip_count = 10
                self.release_machine_change_count = 2
                self.actions = []
                self.close = Mock()

            def reset(self, seed):
                return np.zeros(34), {"action_mask": [True, True, False]}

            def step(self, action):
                self.actions.append(action)
                return np.zeros(34), 0., len(self.actions) == 2, False, {
                    "action_mask": [True, True, True], "release_count": 2}

        env = FakeEnv()
        with patch.object(training, "build_env", return_value=env) as build:
            row = training._validate_one_greedy(FixedPolicy(), torch.device("cpu"), 999, "urgent")
        build.assert_called_once_with(scenario_override="urgent", decision_interval_override=1)
        self.assertEqual(env.actions, [1, 2])
        self.assertEqual(row["PPO_Count"], 1)
        self.assertEqual(row["Greedy_Count"], 1)
        self.assertEqual(row["HOLD_Count"], 0)
        self.assertAlmostEqual(row["OBJ"], 33.)
        self.assertAlmostEqual(row["Stability_Cost"], 6.)
        env.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
