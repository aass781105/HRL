"""Fixed ordinary-slack sweeps must not become Greedy or upper-policy tests."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

with patch.object(sys, "argv", [sys.argv[0]]):
    import hrl_main
    import hrl_orchestrator

from analysis.run_baseline_sensitivity import run_case
from analysis.run_slack_threshold_sweep import cutoff_key, label_result, validate_sweep


class SlackThresholdTests(unittest.TestCase):
    def test_strict_ordinary_slack_cutoffs(self):
        future = [{"machine": machine, "start": 20.0} for machine in range(2)]
        for cutoff in (50, 100, 150, -50, -100, -150):
            self.assertTrue(hrl_main.should_release_slack_threshold(1, cutoff - 1, cutoff, 10, future, 2))
            self.assertFalse(hrl_main.should_release_slack_threshold(1, cutoff, cutoff, 10, future, 2))
            self.assertFalse(hrl_main.should_release_slack_threshold(1, cutoff + 1, cutoff, 10, future, 2))

    def test_future_work_fallback_is_not_instantaneous_idle(self):
        rows = [{"machine": 0, "start": 5.0, "end": 100.0},
                {"machine": 1, "start": 20.0, "end": 30.0}]
        self.assertTrue(hrl_main.should_release_slack_threshold(1, 1000, -150, 10, rows, 2))
        self.assertFalse(hrl_main.should_release_slack_threshold(0, -1000, 150, 10, [], 2))

    def test_cutoff_is_set_after_configure(self):
        configs = SimpleNamespace()

        def configure(*_args):
            configs.hl_gate_policy = "slack_threshold"
            configs.hl_buffer_slack_release_threshold = 0
            return Path("unused")

        def stop_before_simulation(*_args, **_kwargs):
            self.assertEqual(configs.hl_gate_policy, "slack_threshold")
            self.assertEqual(configs.hl_buffer_slack_release_threshold, -150)
            self.assertEqual(configs.greedy_swap_candidates, 0)
            self.assertEqual(configs.greedy_swap_passes, 0)
            raise RuntimeError("verified before simulation")

        with patch("analysis.run_baseline_sensitivity.configure", side_effect=configure), \
                patch("pathlib.Path.mkdir", side_effect=stop_before_simulation):
            with self.assertRaisesRegex(RuntimeError, "verified before simulation"):
                run_case(None, configs, {"device": "cpu"}, {}, Path("config"), Path("unused"),
                         "slack0", 1, 160, 0, 0, slack_threshold=-150)
        self.assertEqual(hrl_orchestrator.GREEDY_TAIL_SLACK_THRESHOLD, 0)

    def test_reject_cutoff_for_upper_or_greedy_policy(self):
        for method, cutoff in (("s050p050", 50), ("slack0", float("nan"))):
            with self.assertRaises(ValueError):
                run_case(None, None, {}, {}, Path("config"), Path("unused"), method, 1, 160,
                         slack_threshold=cutoff)

    def test_result_labels_and_complete_case_validation(self):
        result = label_result({"OBJ_S050_P050": "2000", "Checkpoint_Path": ""}, 100)
        self.assertEqual(result["Slack_Threshold"], 100)
        self.assertFalse(result["Upper_Checkpoint_Used"])
        self.assertEqual(result["Local_Search_Operator"], "not_used")
        self.assertNotEqual(cutoff_key(50), cutoff_key(-50))
        with self.assertRaisesRegex(ValueError, "Expected 2 results, got 0"):
            validate_sweep([], [1], [0, 50], 160, complete=True)


if __name__ == "__main__":
    unittest.main()
