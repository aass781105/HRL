"""Check the read-only Slack collection inputs and summary grouping."""

from pathlib import Path
import unittest
from unittest.mock import patch

from analysis import consolidate_slack0_results as collection


class ConsolidateSlackTests(unittest.TestCase):
    def test_loads_only_fifteen_slack_cases_without_writing(self):
        before = collection.sha256(collection.SOURCE)
        with patch.object(collection, "write_csv", side_effect=AssertionError("Read only")):
            rows = collection.load_slack_cases()
        self.assertEqual(len(rows), 15)
        self.assertEqual({r["Method_Key"] for r in rows}, {"slack0"})
        self.assertEqual(collection.sha256(collection.SOURCE), before)

    def test_existing_logs_match_raw_metrics_and_actions(self):
        for row in collection.load_slack_cases():
            with self.subTest(scenario=row["Scenario"], seed=row["Seed"]):
                steps = collection.verify_case(row)
                self.assertEqual(len(steps), 160)
                self.assertEqual(int(row["Greedy_Count"]), 0)

    def test_summary_has_three_scenarios_and_overall(self):
        tables, numeric = collection.summarize(collection.load_slack_cases())
        self.assertEqual([r["Cases"] for r in tables], [5, 5, 5, 15])
        self.assertEqual([r["Scenario"] for r in tables], [*collection.SCENARIOS, "All"])
        self.assertAlmostEqual(numeric[-1]["OBJ_Mean"], 2863.605084137949, places=6)

    def test_refuses_to_overwrite_existing_directory(self):
        with self.assertRaises(FileExistsError):
            collection.consolidate(output=collection.ROOT / "analysis_results")


if __name__ == "__main__":
    unittest.main()
