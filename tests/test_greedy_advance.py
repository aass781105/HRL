"""Allow old future operations to advance without relaxing physical constraints."""

import random
import unittest
from unittest.mock import patch

import greedy_insertion as greedy
from lower_schedule_validation import validate_schedule
from tests.test_greedy_insertion import job


def full_candidate_evaluator(ops, jobs, queues, active, locked, t_now, key,
                             current, job_prev, duration_by_key, job_successors=None):
    following = {op: sequence[index + 1] if index + 1 < len(sequence) else None
                 for sequence in jobs.values() for index, op in enumerate(sequence)}

    def evaluate(machine, position):
        candidate_queues = [list(queue) for queue in queues]
        candidate_queues[machine].insert(position, key)
        old_machine = ops[key].machine
        ops[key].machine = machine
        try:
            return greedy._evaluate(
                ops, jobs, candidate_queues, active | {key}, locked, t_now, len(queues),
                job_prev=job_prev, job_next=following, duration_by_key=duration_by_key,
            )
        finally:
            ops[key].machine = old_machine

    return evaluate


class GreedyAdvanceTests(unittest.TestCase):
    def test_disabled_local_search_also_compacts_old_future_work(self):
        old_jobs = [job(1, [{0: 2}], due=200)]
        old = [dict(job=1, op=0, machine=0, start=100, end=102)]
        rows = greedy.greedy_insert(old, old_jobs, [], 10, 1, variant="greedy_swap",
                                    swap_candidates=0, swap_passes=0)
        self.assertEqual((rows[0]["start"], rows[0]["end"]), (10, 12))
        self.assertEqual(old[0]["start"], 100)
        validate_schedule(rows, old_jobs, 1, old, 10, method="greedy_insertion")

    def test_compaction_respects_arrival_and_running_job_predecessor(self):
        old_jobs = [job(1, [{0: 4}, {1: 3}], due=100),
                    job(2, [{0: 2}], due=100, t_arrive=6)]
        old = [dict(job=1, op=0, machine=0, start=0, end=4),
               dict(job=1, op=1, machine=1, start=30, end=33),
               dict(job=2, op=0, machine=0, start=40, end=42)]
        rows = greedy.greedy_insert(old, old_jobs, [], 2, 2)
        by_key = {(r["job"], r["op"]): r for r in rows}
        self.assertEqual((by_key[(1, 0)]["start"], by_key[(1, 0)]["end"]), (0, 4))
        self.assertEqual(by_key[(1, 1)]["start"], 4)
        self.assertEqual(by_key[(2, 0)]["start"], 6)
        validate_schedule(rows, old_jobs, 2, old, 2, method="greedy_insertion")

    def test_validation_still_rejects_time_machine_order_and_fixed_changes(self):
        old_jobs = [job(1, [{0: 2, 1: 2}], t_arrive=10)]
        old = [dict(job=1, op=0, machine=0, start=100, end=102)]
        for row in (dict(job=1, op=0, machine=1, start=10, end=12),
                    dict(job=1, op=0, machine=0, start=9, end=11)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_schedule([row], old_jobs, 2, old, 10, method="greedy_insertion")
        old_jobs = [job(1, [{0: 2}]), job(2, [{0: 2}])]
        old = [dict(job=1, op=0, machine=0, start=20, end=22),
               dict(job=2, op=0, machine=0, start=30, end=32)]
        reversed_rows = [dict(job=2, op=0, machine=0, start=10, end=12),
                         dict(job=1, op=0, machine=0, start=12, end=14)]
        with self.assertRaisesRegex(ValueError, "old machine order"):
            validate_schedule(reversed_rows, old_jobs, 1, old, 10, method="greedy_insertion")
        before = [dict(job=1, op=0, machine=0, start=0, end=2)]
        changed = [dict(job=1, op=0, machine=0, start=1, end=3)]
        with self.assertRaisesRegex(ValueError, "Fixed operation changed"):
            validate_schedule(changed, old_jobs[:1], 1, before, 1, method="greedy_insertion")

    def test_incremental_search_matches_full_recomputation_with_original_idle(self):
        for seed in range(12):
            rng = random.Random(seed)
            old_jobs = [job(jid, [{m: rng.randint(1, 9) for m in range(3)} for _ in range(3)],
                            due=rng.randint(15, 40)) for jid in (1, 2, 3)]
            new_jobs = [job(jid, [{m: rng.randint(1, 9) for m in range(3)} for _ in range(2)],
                            due=rng.randint(10, 35), t_arrive=3) for jid in (8, 9)]
            old = greedy.greedy_insert([], [], old_jobs, 0, 3)
            for row in old:
                if row["start"] >= 3:
                    row["start"] += 30
                    row["end"] += 30
            incremental = greedy.greedy_insert(old, old_jobs, new_jobs, 3, 3)
            with patch.object(greedy, "_prepare_incremental_evaluator", full_candidate_evaluator):
                exact = greedy.greedy_insert(old, old_jobs, new_jobs, 3, 3)
            self.assertEqual(incremental, exact, seed)
            validate_schedule(incremental, old_jobs + new_jobs, 3, old, 3,
                              method="greedy_insertion")


if __name__ == "__main__":
    unittest.main()
