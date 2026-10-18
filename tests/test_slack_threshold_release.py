import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "argv", [sys.argv[0]]):
    from hrl_main import should_release_slack_threshold


class SlackThresholdReleaseTests(unittest.TestCase):
    def test_empty_buffer_never_releases(self):
        self.assertFalse(should_release_slack_threshold(0, -1, 0, 100, [], 2))

    def test_negative_slack_releases_before_plan_finishes(self):
        self.assertTrue(should_release_slack_threshold(1, -1, 0, 100, [
            {"machine": 0, "start": 150}, {"machine": 1, "start": 160},
        ], 2))

    def test_busy_machine_without_later_operation_releases_nonurgent_buffer(self):
        rows = [
            {"machine": 0, "start": 90, "end": 110},
            {"machine": 1, "start": 150, "end": 160},
        ]
        self.assertTrue(should_release_slack_threshold(1, 20, 0, 100, rows, 2))

    def test_all_machines_with_future_work_hold_nonurgent_buffer(self):
        rows = [
            {"machine": 0, "start": 101}, {"machine": 1, "start": 200},
        ]
        self.assertFalse(should_release_slack_threshold(1, 20, 0, 100, rows, 2))
        self.assertFalse(should_release_slack_threshold(1, 0, 0, 100, rows, 2))

    def test_no_machine_does_not_trigger_fallback(self):
        self.assertFalse(should_release_slack_threshold(1, 20, 0, 100, [], 0))


if __name__ == "__main__":
    unittest.main()
