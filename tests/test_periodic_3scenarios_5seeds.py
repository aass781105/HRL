"""Periodic protocol checks without launching a scheduling simulation."""

import unittest
from unittest.mock import patch

from analysis import run_periodic_3scenarios_5seeds as evaluation


class PeriodicCollectionTests(unittest.TestCase):
    def test_cached_baseline_has_all_cadences_and_seeds(self):
        before = evaluation.sha256(evaluation.SOURCE)
        with patch.object(evaluation, "run_case", side_effect=AssertionError("No reruns")):
            rows = evaluation.load_baseline()
        self.assertEqual(len(rows), 25)
        self.assertEqual({r["Cadence"] for r in rows}, {1, 5, 10, 15, 20})
        self.assertEqual(evaluation.sha256(evaluation.SOURCE), before)

    def test_cached_instances_match_slack_and_actions(self):
        hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"]
                  for r in evaluation.read_csv(evaluation.SLACK)}
        for row in evaluation.load_baseline():
            steps = evaluation.verify_case(row, hashes)
            self.assertEqual(len(steps), 160)
            self.assertEqual(row["PPO_Count"], 160 // row["Cadence"])

    def test_all_objective_ratios_come_from_same_raw_metrics(self):
        row = evaluation.load_baseline()[0]
        self.assertAlmostEqual(row["OBJ"], row["OBJ_S050_P050"])
        self.assertAlmostEqual(row["OBJ_S100_P000"], row["Stability_Cost"])
        self.assertAlmostEqual(row["OBJ_S000_P100"], row["Performance_Cost"])
        self.assertEqual(row["Greedy_Count"], 0)


if __name__ == "__main__":
    unittest.main()
