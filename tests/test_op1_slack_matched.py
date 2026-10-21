import unittest

from analysis.validate_op1_slack_matched import TRACES, select_pairs
from analysis.summarize_op1_slack_validation import auc, risk_summary


def sample(scenario, seed, event, ordinary, op1, td=0):
    return {"Scenario": scenario, "Seed": seed, "Event": event,
            "Ordinary_Slack": ordinary, "OP1_Slack": op1, "Candidate_TD": td}


class MatchingTests(unittest.TestCase):
    def records(self):
        return [sample(scenario, seed, event, ordinary, op1)
                for scenario, seed in TRACES
                for event, ordinary, op1 in ((10, 100., -30.), (11, 102., 20.),
                                              (12, 200., 40.), (13, 300., -5.))]

    def test_closest_opposite_sign_pairs_within_same_trace(self):
        chosen = select_pairs(self.records())
        self.assertEqual(len(chosen), 6)
        self.assertTrue(all(r["Event"] in (10, 11) for r in chosen))
        self.assertTrue(all(r["Pair_Ordinary_Slack_Gap"] == 2 for r in chosen))
        self.assertTrue(all(len(r["Case"]) < 12 for r in chosen))

    def test_matching_does_not_use_outcomes(self):
        data = self.records()
        before = [(r["Scenario"], r["Event"]) for r in select_pairs(data)]
        for index, row in enumerate(data):
            row["Candidate_TD"] = index * 999
            row["PPO_Final_OBJ"] = -index * 99
        self.assertEqual(before, [(r["Scenario"], r["Event"]) for r in select_pairs(data)])

    def test_ordinary_positive_range_and_original_cases_excluded(self):
        data = self.records() + [sample("baseline", 3, 85, 102, -100),
                                sample("urgent", 2, 20, 0, -30),
                                sample("burst_cluster", 2, 21, 501, 10)]
        self.assertTrue(all(r["Event"] in (10, 11) for r in select_pairs(data)))

    def test_missing_opposite_sign_rejected(self):
        with self.assertRaisesRegex(ValueError, "No opposite-sign pair"):
            select_pairs([r for r in self.records() if r["OP1_Slack"] < 0])

    def test_auc_includes_ties_and_reversed_order(self):
        self.assertEqual(auc([2, 1], [True, False]), 1)
        self.assertEqual(auc([1, 2], [True, False]), 0)
        self.assertEqual(auc([1, 1], [True, False]), .5)
        self.assertIsNone(auc([1], [True]))

    def test_positive_signal_does_not_imply_on_time(self):
        rows = [dict(Candidate_TD=10, OP1_Slack=20),
                dict(Candidate_TD=10, OP1_Slack=-20),
                dict(Candidate_TD=0, OP1_Slack=10)]
        result = risk_summary(rows, "OP1_Slack")
        self.assertEqual((result["TP"], result["FN"], result["FP"], result["TN"]), (1, 1, 0, 1))
        self.assertEqual(result["Recall"], .5)


if __name__ == "__main__":
    unittest.main()
