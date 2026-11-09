"""CIIE mixed-scenario sensitivity configs preserve the tested 0505 setup."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

with patch.object(sys, "argv", [sys.argv[0]]):
    from params import configs
    from hrl_main import compute_composite_objective
    from stability_metrics import get_objective_component_weights
    from train_hl_ppo_gate import compute_training_objective, stability_reward_components

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (("CIIE1000", 1., 0.), ("CIIE0703", .7, .3), ("CIIE0505", .5, .5),
          ("CIIE0307", .3, .7), ("CIIE0010", 0., 1.))


def read_config(name):
    return yaml.safe_load((ROOT / "yaml_config" / (name + ".yml")).read_text(encoding="utf-8"))


class CIIESensitivityConfigTests(unittest.TestCase):
    def test_only_objective_reward_and_output_names_differ(self):
        base = read_config("CIIE0505")
        allowed = {"hl_obj_stability_coef", "hl_obj_performance_coef",
                   "hl_td_reward_coef", "hl_mk_reward_coef", "hl_stability_reward_coef",
                   "hl_ppo_name", "hl_ppo_model_path"}
        for name, stability, performance in GROUPS:
            values = read_config(name)
            with self.subTest(name=name):
                self.assertEqual({k: v for k, v in base.items() if k not in allowed},
                                 {k: v for k, v in values.items() if k not in allowed})
                self.assertEqual(values["hl_obj_stability_coef"], stability)
                self.assertEqual(values["hl_obj_performance_coef"], performance)
                self.assertAlmostEqual(values["hl_stability_reward_coef"], .01 * stability)
                self.assertAlmostEqual(values["hl_td_reward_coef"], .25 * performance)
                self.assertAlmostEqual(values["hl_mk_reward_coef"], .25 * performance)
                self.assertEqual(values["hl_buffer_penalty_coef"], 0.)
                self.assertEqual(values["hl_env_scenario"], "mixed_base_urgent_burst")

    def test_output_paths_are_unique_and_match_names(self):
        paths = []
        for name, _, _ in GROUPS:
            values = read_config(name)
            self.assertEqual(values["hl_ppo_name"], name)
            self.assertEqual(Path(values["hl_ppo_model_path"]).stem, name)
            paths.append(values["hl_ppo_model_path"])
        self.assertEqual(len(set(paths)), 5)

    def test_training_and_validation_objectives_use_requested_ratios(self):
        raw = np.asarray([10000., 20., 4.])
        # SC = .001*10000 + .1*20 + 2*4 = 20; P = .5*(1200+300) = 750.
        for name, stability, performance in GROUPS:
            with self.subTest(name=name), patch.dict(vars(configs), read_config(name)):
                expected = stability * 20. + performance * 750.
                self.assertAlmostEqual(compute_composite_objective(1200, 300, *raw), expected)
                self.assertAlmostEqual(compute_training_objective(1200, 300, raw), expected, places=4)
                self.assertEqual(get_objective_component_weights(configs),
                                 (.5 * performance, .5 * performance,
                                  .001 * stability, .1 * stability, 2. * stability))
                np.testing.assert_allclose(stability_reward_components(raw),
                                           -.01 * stability * np.asarray([10., 2., 8.]), atol=1e-7)

    def test_release_delta_rewards_align_with_objective_up_to_initial_constant(self):
        raw = np.asarray([10000., 20., 4.])
        initial_mk, initial_td = 500., 10.
        final_mk, final_td = 1200., 300.
        for name, _, _ in GROUPS:
            values = read_config(name)
            scale = (values["low"] + values["high"]) / 2.
            with self.subTest(name=name), patch.dict(vars(configs), values):
                performance_reward = (
                    -values["hl_mk_reward_coef"] * (final_mk - initial_mk) / scale
                    -values["hl_td_reward_coef"] * (final_td - initial_td) / scale)
                reward = performance_reward + float(stability_reward_components(raw).sum())
                final_obj = compute_composite_objective(final_mk, final_td, *raw)
                initial_obj = compute_composite_objective(initial_mk, initial_td, 0., 0., 0.)
                self.assertAlmostEqual(reward, -.01 * (final_obj - initial_obj), places=6)


if __name__ == "__main__":
    unittest.main()
