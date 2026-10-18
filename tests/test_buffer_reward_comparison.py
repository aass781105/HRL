"""Guard against accidentally comparing differently configured upper policies."""

import unittest

from analysis.run_buffer_reward_comparison import validate_comparison, validate_model_configs


class BufferComparisonTests(unittest.TestCase):
    def configs(self):
        with_buffer = dict(hl_action_mode="lower_methods", hl_env_scenario="baseline",
                           greedy_swap_candidates=0, greedy_swap_passes=0,
                           hl_obj_stability_coef=.5, hl_obj_performance_coef=.5,
                           hl_buffer_penalty_coef=.01, hl_td_reward_coef=.125,
                           hl_ppo_name="original", hl_ppo_model_path="original.pth")
        control = {**with_buffer, "hl_buffer_penalty_coef": 0,
                   "hl_ppo_name": "control", "hl_ppo_model_path": "control.pth"}
        return with_buffer, control

    def test_only_buffer_and_names_may_differ(self):
        original, control = self.configs()
        validate_model_configs(original, control)
        control["hl_td_reward_coef"] = .1
        with self.assertRaisesRegex(ValueError, "beyond buffer"):
            validate_model_configs(original, control)

    def test_wrong_buffer_reference_is_rejected(self):
        original, control = self.configs()
        original["hl_buffer_penalty_coef"] = .005
        with self.assertRaises(ValueError):
            validate_model_configs(original, control)

    def test_incomplete_or_duplicate_case_sets_are_rejected(self):
        validate_comparison([], [1, 2], 160)
        with self.assertRaises(ValueError):
            validate_comparison([], [1, 2], 160, complete=True)
        row = {"Method_Key": "with_buf", "Seed": "1"}
        with self.assertRaises(ValueError):
            validate_comparison([row, row], [1, 2], 160)


if __name__ == "__main__":
    unittest.main()
