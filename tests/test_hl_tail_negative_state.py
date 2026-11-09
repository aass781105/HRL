"""Shared all-buffer tail urgency, batch admission, and policy masking."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

with patch.object(sys, "argv", [sys.argv[0]]):
    import hl_gate_env as training
    import hrl_main as evaluation
    from hrl_orchestrator import GlobalTimelineOrchestrator, JobSpec, OperationSpec
    from model.hl_gate_state import (
        calculate_hl_gate_state, compute_buffer_tail_slack_stats,
        earliest_machine_free_time,
    )
    from model.hl_ppo_gate_model import HLPPOGateNet


class NegativeTailStateTests(unittest.TestCase):
    def previous_ratio_config(self, root):
        path = root / "HLPPO_mch2_u200_n30_p15_state34_tailneg_g5_mask.yml"
        if path.exists():
            return yaml.safe_load(path.read_text(encoding="utf-8"))
        manifest = root.parent / "analysis_results/state34_tail5_vs_state33_state32_mch2_3s5_20261022/manifest.json"
        return json.loads(manifest.read_text(encoding="utf-8"))["config_snapshot"]

    def make_orch(self, margins, tails=(20., 100.)):
        orch = object.__new__(GlobalTimelineOrchestrator)
        orch.t, orch.M = 10., 2
        orch.machine_free_time = np.asarray(tails, dtype=float)
        reference = earliest_machine_free_time(tails, orch.t)
        orch.buffer = [
            JobSpec(i, [OperationSpec(time_row=[2., 2.], avg_proc_time=2.)],
                    {"due_date": reference + 2. + margin, "total_proc_time": 2.})
            for i, margin in enumerate(margins)
        ]
        return orch

    def test_earliest_all_machine_tail_clamped_to_now(self):
        for tails, expected in [
            ([20., 100., 30.], 20.), ([20., 100., 0.], 10.),
            ([np.nan, 25., np.inf], 25.), ([], 10.),
            ([np.nan, np.inf, -np.inf], 10.),
        ]:
            with self.subTest(tails=tails):
                self.assertEqual(earliest_machine_free_time(tails, 10.), expected)

    def test_state_aggregates_all_jobs_while_greedy_selects_only_five(self):
        orch = self.make_orch([-1., -2., -3., -4., -5., -6., -7., 0., 1.])
        with patch.multiple(training.configs, greedy_buffer_selection="negative_tail_slack",
                            greedy_max_orders_per_release=5):
            self.assertEqual([j.job_id for j in orch.greedy_buffer_candidates()], [6, 5, 4, 3, 2])
        stats = orch.get_buffer_tail_slack_stats()
        self.assertAlmostEqual(stats["negative_slack_ratio"], 7. / 9.)
        self.assertEqual(stats["negative_slack_count"], 7)
        self.assertEqual(stats["negative_slack_sum"], 28.)
        obs = calculate_hl_gate_state(
            len(orch.buffer), orch.machine_free_time, 10., 2, 0, 5., 0., 0.,
            buffer_jobs=orch.buffer)
        self.assertEqual(obs.shape, (34,))
        np.testing.assert_allclose(obs[32:], [np.log1p(7), 28. / 5.], atol=1e-6)

    def test_log_count_is_not_diluted_by_positive_slack_jobs(self):
        observations = []
        for margins in ([-2., -1.], [-2., -1., 0., 5., 10.]):
            orch = self.make_orch(margins)
            observations.append(calculate_hl_gate_state(
                len(orch.buffer), orch.machine_free_time, 10., 2, 0, 5., 0., 0.,
                buffer_jobs=orch.buffer))
        self.assertAlmostEqual(float(observations[0][32]), np.log1p(2), places=6)
        np.testing.assert_array_equal(observations[0][32:], observations[1][32:])

    def test_strict_negative_cutoff_empty_and_stable_ties(self):
        config = SimpleNamespace(hl_action_mode="lower_methods")
        with patch.multiple(training.configs, greedy_buffer_selection="negative_tail_slack",
                            greedy_max_orders_per_release=5):
            for margins, ids in [([], []), ([0., 1.], []),
                                 ([-1.], [0]), ([-1., -2., -2., 0.], [1, 2, 0])]:
                with self.subTest(margins=margins):
                    orch = self.make_orch(margins)
                    self.assertEqual([j.job_id for j in orch.greedy_buffer_candidates()], ids)
                    mask = training.get_hl_action_mask(orch, 10., config)
                    self.assertEqual(mask.tolist(), [True, True, bool(ids)])
                    stats = orch.get_buffer_tail_slack_stats()
                    self.assertEqual(stats["negative_slack_count"], len(ids))
                    if not ids:
                        self.assertEqual(stats["negative_slack_sum"], 0.)
                        obs = calculate_hl_gate_state(
                            len(orch.buffer), orch.machine_free_time, 10., 2, 0, 5., 0., 0.,
                            buffer_jobs=orch.buffer)
                        np.testing.assert_array_equal(obs[32:], [0., 0.])

    def test_tail_state_is_not_ordinary_slack_or_average_tail(self):
        orch = self.make_orch([-5., 5.], tails=(20., 100.))
        # Ordinary slacks are +5/+15, average-tail slacks -45/-35.
        self.assertEqual(orch.tail_slack_reference_time(), 20.)
        stats = compute_buffer_tail_slack_stats(orch.buffer, orch.machine_free_time, 10.)
        self.assertEqual(stats["negative_slack_ratio"], 0.5)
        self.assertEqual(stats["negative_slack_count"], 1)
        self.assertEqual(stats["negative_slack_sum"], 5.)
        # The same work fallback as ordinary slack and Greedy admission.
        for item in orch.buffer:
            item.meta.pop("total_proc_time")
        self.assertEqual(orch.get_buffer_tail_slack_stats(), stats)

    def test_masked_greedy_probability_zero_and_finite_entropy(self):
        logits = torch.tensor([[0., 0., 100.], [0., 0., 100.]], requires_grad=True)
        masks = [[True, True, False], [True, True, True]]
        distribution = torch.distributions.Categorical(
            logits=training.mask_hl_action_logits(logits, masks))
        self.assertEqual(float(distribution.probs[0, 2]), 0.)
        self.assertTrue(torch.isfinite(distribution.entropy()).all())
        loss = -distribution.log_prob(torch.tensor([0, 2])).mean() - distribution.entropy().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_explicit_invalid_greedy_rejected_without_mutating_buffer(self):
        env = object.__new__(training.HLGateEnv)
        env.orch = self.make_orch([0., 1.])
        env.t_now, env.t_next = 10., 11.
        env.events_done, env._prev_arrival_time = 0, 9.
        before = list(env.orch.buffer)
        with patch.multiple(training.configs, hl_action_mode="lower_methods",
                            greedy_buffer_selection="negative_tail_slack",
                            greedy_max_orders_per_release=5):
            with self.assertRaisesRegex(ValueError, "Greedy is unavailable"):
                env._single_arrival_step(2)
        self.assertEqual(env.orch.buffer, before)

    def test_old_checkpoint_dimension_is_not_silently_adapted(self):
        old = HLPPOGateNet(obs_dim=33, n_actions=3, hidden=16, num_layers=1)
        current = HLPPOGateNet(obs_dim=34, n_actions=3, hidden=16, num_layers=1)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            current.load_state_dict(old.state_dict())

    def test_new_yaml_preserves_unrelated_settings_and_uses_distinct_weights(self):
        root = Path(__file__).resolve().parents[1] / "yaml_config"
        previous = root / "HLPPO_mch2_u200_n15_e4_ep5_state33_op1_l1_ent010_005.yml"
        if previous.exists():
            old = yaml.safe_load(previous.read_text(encoding="utf-8"))
        else:
            # Historical YAMLs may be archived locally after training.
            source = subprocess.run(
                ["rtk", "proxy", "git", "show", "8073f7a:yaml_config/" + previous.name],
                cwd=root.parent, capture_output=True, check=True,
            ).stdout
            old = yaml.safe_load(source)
        current = self.previous_ratio_config(root)
        changed = {key for key in old.keys() | current.keys() if old.get(key) != current.get(key)}
        self.assertEqual(changed, {"greedy_buffer_selection", "greedy_max_orders_per_release",
                                   "hl_ppo_name", "hl_ppo_model_path"})
        self.assertEqual(current["greedy_buffer_selection"], "negative_tail_slack")
        self.assertEqual(current["greedy_max_orders_per_release"], 5)
        self.assertIn("state34_tailneg_g5_mask", current["hl_ppo_name"])
        self.assertEqual(Path(current["hl_ppo_model_path"]).stem, current["hl_ppo_name"])

    def test_count_state_yaml_uses_21_envs_in_partial_waves_and_new_weights(self):
        from model.hl_logical_env import parallel_env_count

        root = Path(__file__).resolve().parents[1] / "yaml_config"
        old = self.previous_ratio_config(root)
        current = yaml.safe_load((root / "CIIE0505.yml").read_text(encoding="utf-8"))
        expected = {
            "hl_ppo_updates": 300, "hl_ppo_num_envs": 21,
            "hl_ppo_max_parallel_envs": 11, "hl_ppo_update_epochs": 4,
            "hl_ppo_minibatch_size": 840,
        }
        for key, value in expected.items():
            self.assertEqual(current[key], value)
        changed = {key for key in old.keys() | current.keys() if old.get(key) != current.get(key)}
        self.assertEqual(changed, set(expected) | {"hl_ppo_name", "hl_ppo_model_path"})
        self.assertEqual(parallel_env_count(21, 11), 11)
        decisions = current["event_horizon"] // current["hl_gate_decision_interval"]
        self.assertEqual(decisions * current["hl_ppo_num_envs"], 2 * current["hl_ppo_minibatch_size"])
        self.assertEqual(current["hl_ppo_instance_episodes"], 20)
        self.assertEqual(current["hl_ppo_validate_every"], 20)
        self.assertEqual(current["hl_ppo_name"], "CIIE0505")
        self.assertEqual(Path(current["hl_ppo_model_path"]).stem, current["hl_ppo_name"])
        self.assertNotEqual(current["hl_ppo_name"], old["hl_ppo_name"])

    def test_native_evaluation_masks_greedy_before_argmax_and_clears_terminal_buffer(self):
        from tests.test_dynamic_lower_methods import MaskPolicy

        lower = MaskPolicy()
        lower.eval = lambda: lower
        model = HLPPOGateNet(obs_dim=34, n_actions=3, hidden=16, num_layers=1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.policy_head.bias.copy_(torch.tensor([1., 0., 100.]))
        settings = {
            "device": "cpu", "scheduler_type": "PPO", "ll_ppo_model_path": "",
            "hl_gate_policy": "ppo", "hl_action_mode": "lower_methods",
            "hl_env_scenario": "custom", "hl_env_scenario_resolved": "",
            "hl_td_signal_source": "agent_only", "hl_td_credit_mode": "step_only",
            "hl_use_ll_buffer_embedding": False, "hl_eval_action_selection": "greedy",
            "n_m": 3, "init_jobs": 2, "low": 2, "high": 15,
            "hl_due_date_urgent_prob": 0., "hl_due_date_k_normal_low": 1000.,
            "hl_due_date_k_normal_high": 1000.,
            "arrival_mode": "uniform", "interarrival_uniform_low": 2.,
            "interarrival_uniform_high": 3., "hl_burst_size_mode": "fixed",
            "hl_burst_size_low": 1, "hl_burst_size_high": 1,
            "hl_bottleneck_order_prob": 0., "ll_rollout_k": 1,
            "ll_eval_action_selection": "greedy", "fast_mode": True,
            "greedy_buffer_selection": "negative_tail_slack", "greedy_max_orders_per_release": 5,
            "hl_release_log_all_steps": True,
        }
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(vars(evaluation.configs), settings), \
             patch("hrl_orchestrator.ll_ppo_initialize", return_value=SimpleNamespace(policy=lower)), \
             patch.object(evaluation, "HLPPOGateNet", return_value=model), \
             patch.object(evaluation, "resolve_high_level_weight_path", return_value="unused.pth"), \
             patch.object(torch, "load", return_value=model.state_dict()), \
             patch.object(GlobalTimelineOrchestrator, "get_candidate_op1_slack", side_effect=AssertionError("No OP1")), \
             redirect_stdout(io.StringIO()):
            evaluation.run_event_driven_until_nevents(
                max_events=2, interarrival_mean=2.5, burst_K=1,
                plot_global_dir=directory, write_outputs=True, seed_override=123)
            path = next(Path(directory).rglob("*_release_log.csv"))
            with path.open(newline="", encoding="utf-8") as handle:
                rows = [r for r in csv.DictReader(handle) if r["Record_Type"] == "STEP"]
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["Action_Requested"] for r in rows], ["0", "0"])
            self.assertEqual([r["Greedy_Available"] for r in rows], ["0", "0"])
            self.assertEqual([r["Action_Executed"] for r in rows], ["0", "1"])
            self.assertEqual(rows[-1]["Buffer_Jobs_After"], "0")


if __name__ == "__main__":
    unittest.main()
