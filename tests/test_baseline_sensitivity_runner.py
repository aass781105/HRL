"""Keep training search disabled; legacy swap knobs now enable relocation."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis.run_baseline_sensitivity import (
    apply_test_swap,
    load_inputs,
    reusable_non_greedy_rows,
    run_case,
    validate_results,
)


class EvaluationSwapTests(unittest.TestCase):
    def test_selected_models_do_not_require_unfinished_checkpoint(self):
        values = {
            "hl_action_mode": "lower_methods", "hl_env_scenario": "baseline",
            "greedy_swap_candidates": 0, "greedy_swap_passes": 0,
            "hl_buffer_penalty_coef": 0.0, "hl_obj_stability_coef": .5,
            "hl_obj_performance_coef": .5, "hl_ppo_model_path": "weights.pth",
        }
        with patch("pathlib.Path.read_text", return_value="ignored") as read, \
                patch("yaml.safe_load", return_value=values), \
                patch("torch.load", side_effect=RuntimeError("selected checkpoint only")):
            with self.assertRaisesRegex(RuntimeError, "selected checkpoint only"):
                load_inputs([1], {"s050p050": "selected"}, "zero")
            self.assertEqual(read.call_count, 1)

    def test_subset_validation_checks_only_selected_methods(self):
        with self.assertRaisesRegex(ValueError, "Expected 1 results, got 0"):
            validate_results([], [1], 160, complete=True, methods={"s050p050": "selected"})
        with self.assertRaisesRegex(ValueError, "Duplicate or unexpected"):
            validate_results([{"Method_Key": "s000p100", "Seed": 1}], [1], 160,
                             methods={"s050p050": "selected"})

    def test_invalid_selection_and_buffer_mode_are_rejected(self):
        for methods, mode in (({}, "zero"), ({"missing": "bad"}, "zero"),
                              ({"s050p050": "selected"}, "invalid")):
            with self.assertRaises(ValueError):
                load_inputs([1], methods, mode)

    def test_swap_override_does_not_change_training_values(self):
        training = {"greedy_swap_candidates": 0, "greedy_swap_passes": 0}
        configs = SimpleNamespace(**training)
        apply_test_swap(configs, 50, 50)
        self.assertEqual(configs.greedy_variant, "greedy_relocation")
        self.assertEqual((configs.greedy_relocation_candidates, configs.greedy_relocation_passes), (50, 50))
        self.assertEqual((configs.greedy_swap_candidates, configs.greedy_swap_passes), (50, 50))
        self.assertEqual(training, {"greedy_swap_candidates": 0, "greedy_swap_passes": 0})
        apply_test_swap(configs, 0, 0)
        self.assertEqual((configs.greedy_relocation_candidates, configs.greedy_relocation_passes), (0, 0))
        self.assertEqual((configs.greedy_swap_candidates, configs.greedy_swap_passes), (0, 0))

    def test_negative_search_settings_are_rejected(self):
        for candidates, passes in ((-1, 50), (50, -1)):
            with self.assertRaises(ValueError):
                apply_test_swap(SimpleNamespace(), candidates, passes)

    def test_test_override_happens_after_configure(self):
        configs = SimpleNamespace()

        def configure_training(*args):
            configs.greedy_swap_candidates = configs.greedy_swap_passes = 0
            return Path("unused")

        def check_override(*args, **kwargs):
            self.assertEqual(configs.greedy_variant, "greedy_relocation")
            self.assertEqual((configs.greedy_relocation_candidates, configs.greedy_relocation_passes), (50, 50))
            self.assertEqual((configs.greedy_swap_candidates, configs.greedy_swap_passes), (50, 50))
            raise RuntimeError("stop before simulation")

        with patch("analysis.run_baseline_sensitivity.configure", side_effect=configure_training), \
                patch("analysis.run_baseline_sensitivity.apply_test_swap", wraps=apply_test_swap) as override, \
                patch("pathlib.Path.mkdir", side_effect=check_override):
            with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                run_case(None, configs, {"device": "cpu"}, {}, Path("config"),
                         Path("unused"), "s050p050", 1, 160)
            override.assert_called_once_with(configs, 50, 50)

    def test_reuse_excludes_requested_or_executed_greedy(self):
        source = [
            {"Greedy_Count": "0", "Executed_Greedy_Count": "0", "Method_Key": "c01"},
            {"Greedy_Count": "1", "Executed_Greedy_Count": "0", "Method_Key": "s050p050"},
            {"Greedy_Count": "0", "Executed_Greedy_Count": "1", "Method_Key": "s030p070"},
        ]
        reused = reusable_non_greedy_rows(source, Path("source.csv"), [0, 0])
        self.assertEqual(len(reused), 1)
        self.assertEqual(reused[0]["Method_Key"], "c01")
        self.assertEqual(reused[0]["Result_Source"], "reused_no_greedy")
        self.assertEqual(reused[0]["Greedy_Swap_Candidates"], 0)
        self.assertNotIn("Result_Source", source[0])


if __name__ == "__main__":
    unittest.main()
