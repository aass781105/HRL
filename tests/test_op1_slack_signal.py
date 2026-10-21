import copy
import unittest
from unittest.mock import patch

import greedy_insertion as greedy
from analysis.check_op1_slack_signal import op1_probe, restore_job, work_estimate
from tests.test_greedy_insertion import job


class OP1SlackTests(unittest.TestCase):
    def test_probe_matches_initial_insertion_and_does_not_mutate_input(self):
        old = [dict(job=1, op=0, machine=0, start=20., end=25.)]
        original = copy.deepcopy(old)
        old_jobs = [job(1, [{0: 5}], due=100)]
        candidate = job(9, [{0: 3, 1: 5}, {0: 7, 1: 2}], due=18)
        evaluator = greedy._prepare_incremental_evaluator
        with patch.object(greedy, "_greedy_relocation_search", side_effect=AssertionError("No local search")):
            start, machine = op1_probe(old, old_jobs, candidate, 10, 2)
        self.assertIs(greedy._prepare_incremental_evaluator, evaluator)
        rows = greedy.greedy_insert(old, old_jobs, [candidate], 10, 2)
        first = next(r for r in rows if r["job"] == 9 and r["op"] == 0)
        self.assertEqual((start, machine), (first["start"], first["machine"]))
        self.assertEqual(old, original)
        self.assertEqual(len(candidate.operations), 2)

    def test_one_operation_candidate_and_wait_slack_identity(self):
        candidate = job(9, [{0: 3}], due=20, t_arrive=12)
        start, machine = op1_probe([], [], candidate, 10, 1)
        self.assertEqual((start, machine), (12, 0))
        self.assertEqual(20 - start - 3, (20 - 10 - 3) - (start - 10))

    def test_snapshot_work_matches_ordinary_slack_definition(self):
        data = {"id": 9, "meta": {"total_proc_time": 8},
                "ops": [{"time_row": [3, 5], "avg_proc_time": 4}]}
        candidate = restore_job(data)
        self.assertEqual(candidate.operations[0].proc_time_on(1), 5)
        self.assertEqual(work_estimate(data), 8)
        data["meta"]["total_proc_time"] = 0
        self.assertEqual(work_estimate(data), 4)


if __name__ == "__main__":
    unittest.main()
