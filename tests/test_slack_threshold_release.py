import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "argv", [sys.argv[0]]):
    from hrl_main import should_release_slack_threshold


class SlackThresholdReleaseTests(unittest.TestCase):
    def test_empty_buffer_never_releases(self):
        self.assertFalse(should_release_slack_threshold(0, -1, 0, 100, 90))

    def test_negative_slack_releases_before_plan_finishes(self):
        self.assertTrue(should_release_slack_threshold(1, -1, 0, 100, 200))

    def test_completed_plan_releases_nonurgent_buffer(self):
        for end in (90, 100):
            self.assertTrue(should_release_slack_threshold(1, 20, 0, 100, end))

    def test_unfinished_processing_holds_nonurgent_buffer(self):
        self.assertFalse(should_release_slack_threshold(1, 20, 0, 100, 101))
        self.assertFalse(should_release_slack_threshold(1, 0, 0, 100, 101))


if __name__ == "__main__":
    unittest.main()
