from argparse import Namespace
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_state44_handoff as handoff


class State44HandoffTests(unittest.TestCase):
    def run_handoff(self, best_obj, last_obj, diagnostic, *, require_review=False):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        if require_review:
            (directory / handoff.REVIEW_MARKER).touch()
        args = Namespace(run_dir=directory, source_pid=123, source_started=999, python="python")
        scores = {"best_val": best_obj, "last": last_obj}

        def compare(test_dir, result_dir, checkpoint):
            result_dir.mkdir()
            for name in ("paired_metrics.csv", "paired_summary.csv"):
                (result_dir / name).write_text(checkpoint, encoding="utf-8")
            return [dict(Scenario="overall", Previous_OBJ=100.0, New_OBJ=scores[checkpoint],
                         OBJ_Change_Pct=scores[checkpoint] - 100.0)]

        def run_logged(python, command, log):
            if command[0] == "analysis/audit_state44_greedy_recovery.py":
                audit = Path(command[command.index("--output-dir") + 1])
                audit.mkdir()
                (audit / "decision.json").write_text(json.dumps({"decision": diagnostic}), encoding="utf-8")

        with (patch.object(handoff, "process_matches", side_effect=RuntimeError("lookup failed")) as lookup,
              patch.object(handoff, "source_finished", return_value=True),
              patch.object(handoff, "compare_results", side_effect=compare),
              patch.object(handoff, "run_logged", side_effect=run_logged) as launch):
            self.assertEqual(handoff.handoff(args), not require_review)
            lookup.assert_not_called()
        commands = [call.args[1] for call in launch.call_args_list]
        self.assertTrue(str(commands[0][commands[0].index("--weights") + 1]).endswith("_best_val.pth"))
        self.assertTrue(str(commands[1][commands[1].index("--weights") + 1]).endswith("_last.pth"))
        state = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(commands[2][0], "analysis/audit_state44_greedy_recovery.py")
        self.assertEqual(commands[2][commands[2].index("--weights") + 1], state["selected_weight"])
        self.assertEqual((directory / "paired_metrics.csv").read_text(encoding="utf-8"),
                         state["selected_checkpoint"])
        return state, commands

    def test_last_can_win_and_a_clear_audit_starts_6to10(self):
        state, commands = self.run_handoff(105.0, 102.9, "clear")
        self.assertEqual(state["selected_checkpoint"], "last")
        self.assertEqual(state["stage"], "complete")
        self.assertEqual(state["downstream_training"], "training_6to10")
        self.assertFalse(state["regression_at_least_3_percent"])
        self.assertIn("yaml_config/HLPPO_DueChange_6to10.yml", commands[3])

    def test_three_percent_regression_stops_after_both_evaluations(self):
        state, commands = self.run_handoff(103.0, 104.0, "clear")
        self.assertEqual(state["selected_checkpoint"], "best_val")
        self.assertEqual(state["stage"], "review_8to12")
        self.assertTrue(state["regression_at_least_3_percent"])
        self.assertEqual(len(commands), 3)

    def test_tied_checkpoints_prefer_best_val(self):
        state, _ = self.run_handoff(100.0, 100.0, "review")
        self.assertEqual(state["selected_checkpoint"], "best_val")

    def test_verified_miss_starts_state45_instead_of_6to10_even_if_overall_improves(self):
        state, commands = self.run_handoff(97.0, 98.0, "state45")
        self.assertEqual(state["downstream_training"], "training_8to12_state45")
        self.assertIn(f"yaml_config/{handoff.TARGET_STATE45}.yml", commands[3])
        self.assertEqual(len(commands), 4)

    def test_inconclusive_audit_never_starts_training(self):
        state, commands = self.run_handoff(97.0, 98.0, "review")
        self.assertEqual(state["stage"], "review_greedy_diagnosis")
        self.assertEqual(len(commands), 3)

    def test_codex_gate_stops_after_audit_without_starting_training(self):
        state, commands = self.run_handoff(97.0, 98.0, "state45", require_review=True)
        self.assertEqual(state["stage"], "awaiting_codex_review")
        self.assertEqual(state["recommended_training"], "training_8to12_state45")
        self.assertEqual(len(commands), 3)

    def test_codex_approval_must_match_and_only_windows_starts_training(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args = Namespace(run_dir=directory, source_pid=123, source_started=999, python="python")
            branch = "training_8to12_state45"
            handoff.set_status(directory, "awaiting_codex_review", recommended_training=branch,
                               greedy_diagnosis={"decision": "state45"})
            with (patch.object(handoff, "run_lock", side_effect=lambda _: nullcontext(True)),
                  patch.object(handoff, "process_matches", return_value=False),
                  patch.object(handoff, "source_finished", return_value=True),
                  patch.object(handoff, "run_logged") as launch):
                self.assertFalse(handoff.handoff(args))
                with self.assertRaises(ValueError):
                    handoff.approve_branch(directory, "training_6to10")
                handoff.approve_branch(directory, branch)
                launch.assert_not_called()
                self.assertTrue(handoff.handoff(args))
                self.assertTrue(handoff.handoff(args))
                launch.assert_called_once()
                self.assertIn(f"yaml_config/{handoff.TARGET_STATE45}.yml", launch.call_args.args[1])

    def test_retry_only_resets_a_lookup_failure_with_complete_training(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            handoff.set_status(directory, "failed", error="in process_matches: CalledProcessError")
            with (patch.object(handoff, "run_lock", side_effect=lambda _: nullcontext(True)),
                  patch.object(handoff, "source_finished", return_value=False)):
                with self.assertRaisesRegex(ValueError, "complete update-300"):
                    handoff.retry_process_check(directory, 999)
            with (patch.object(handoff, "run_lock", side_effect=lambda _: nullcontext(True)),
                  patch.object(handoff, "source_finished", return_value=True)):
                handoff.retry_process_check(directory, 999)
                state = json.loads((directory / "status.json").read_text(encoding="utf-8"))
                self.assertEqual(state["stage"], "ready_for_evaluation")
                with self.assertRaisesRegex(ValueError, "Only a failed process lookup"):
                    handoff.retry_process_check(directory, 999)
