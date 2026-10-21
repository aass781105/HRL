"""Tests for diagnostic comparisons; these do not run scheduling simulations."""

import copy
import unittest

from analysis.check_hl_worker_path_equivalence import compare_traces


class WorkerEquivalenceAuditTests(unittest.TestCase):
    def make_trace(self):
        return [{"Event": 1, "State": [0., 1., 2.], "Executed_Action": 0,
                 "TD_After": 10., "SC": 3., "Done": False}]

    def test_identical_events(self):
        trace = self.make_trace()
        self.assertEqual(compare_traces(trace, copy.deepcopy(trace)), ([], 0.))

    def test_first_state_and_action_mismatch_are_detected(self):
        left = self.make_trace()
        right = copy.deepcopy(left)
        right[0]["State"][1] += .01
        right[0]["Executed_Action"] = 2
        differences, error = compare_traces(left, right)
        self.assertEqual([row["Field"] for row in differences], ["State", "Executed_Action"])
        self.assertEqual(differences[0]["Event"], 1)
        self.assertAlmostEqual(error, .01)

    def test_scalar_tolerance_and_incomplete_trace(self):
        left = self.make_trace()
        right = copy.deepcopy(left)
        right[0]["TD_After"] += 1e-8
        self.assertEqual(compare_traces(left, right)[0], [])
        self.assertEqual(compare_traces(left, [])[0][0]["Field"], "Trace_Length")


if __name__ == "__main__":
    unittest.main()
