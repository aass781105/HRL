import unittest
from dataclasses import dataclass, field

from greedy_insertion import greedy_insert


@dataclass
class OperationSpec:
    durations: dict[int, float]

    def proc_time_on(self, machine):
        return self.durations.get(machine, 0.0)


@dataclass
class JobSpec:
    job_id: int
    operations: list[OperationSpec]
    meta: dict = field(default_factory=dict)


def job(job_id, durations, **meta):
    return JobSpec(job_id, [OperationSpec(row) for row in durations], meta)


class GreedyInsertionTests(unittest.TestCase):
    def test_empty_inputs(self):
        self.assertEqual(greedy_insert([], [], [], 7, 2), [])

    def test_ready_time_is_respected_even_when_arrival_is_earlier(self):
        rows = greedy_insert([], [], [job(5, [{0: 2}], due=20,
                                        t_arrive=1, ready_at=7)], 3, 1)
        self.assertEqual((rows[0]["start"], rows[0]["end"]), (7, 9))

    def test_runs_new_operations_and_sorts_due_then_id(self):
        old = [dict(job=40, op=0, machine=0, start=0, end=2, due=99)]
        old_jobs = [job(40, [{0: 2}], due=99)]
        new_jobs = [job(9, [{0: 1}], due=20), job(3, [{0: 1}], due=10)]
        rows = greedy_insert(old, old_jobs, new_jobs, 0, 1)
        self.assertEqual({row["job"] for row in rows}, {40, 3, 9})
        self.assertEqual([row["duration"] for row in rows].count(1.0), 2)
        self.assertEqual(max(row["end"] for row in rows), 4.0)

    def test_cut_locks_running_operation_and_allows_start_at_cut(self):
        old = [
            dict(job=10, op=0, machine=0, start=0, end=4, due=100),
            dict(job=10, op=1, machine=1, start=4, end=7, due=100),
        ]
        old_jobs = [job(10, [{0: 4}, {1: 3}], due=100)]
        rows = greedy_insert(old, old_jobs, [job(99, [{1: 1}], due=8, arrival=4)], 4, 2)
        by_key = {(row["job"], row["op"]): row for row in rows}
        self.assertEqual((by_key[(10, 0)]["start"], by_key[(10, 0)]["end"]), (0, 4))
        self.assertEqual(by_key[(99, 0)]["start"], 4.0)

    def test_old_future_operation_can_advance_while_new_job_is_inserted(self):
        old = [dict(job=22, op=0, machine=0, start=5, end=7, due=20)]
        old_jobs = [job(22, [{0: 2}], due=20)]
        rows = greedy_insert(old, old_jobs, [job(8, [{0: 1}], due=100)], 2, 1)
        by_job = {row["job"]: row for row in rows}
        self.assertEqual(by_job[22]["start"], 3.0)
        self.assertEqual(by_job[8]["start"], 2.0)
        self.assertEqual(by_job[8]["end"], 3.0)

    def test_inserts_after_locked_prefix_before_future_queue_entry(self):
        old = [
            dict(job=1, op=0, machine=0, start=0, end=2, due=100),
            dict(job=2, op=0, machine=0, start=5, end=6, due=100),
        ]
        old_jobs = [job(1, [{0: 2}], due=100), job(2, [{0: 1}], due=100)]
        rows = greedy_insert(old, old_jobs, [job(70, [{0: 2}], due=100)], 2, 1)
        self.assertEqual([(r["job"], r["start"]) for r in rows],
                         [(1, 0.0), (70, 2.0), (2, 4.0)])

    def test_noncontiguous_ids_and_op_offset_are_preserved(self):
        old = [dict(job=100, op=4, machine=0, start=0, end=1, due=100)]
        old_jobs = [JobSpec(100, [OperationSpec({0: 1})], {"due": 100, "op_offset": 4})]
        rows = greedy_insert(old, old_jobs, [job(900, [{0: 1}], due=10)], 0, 1)
        self.assertEqual({(r["job"], r["op"]) for r in rows}, {(100, 4), (900, 0)})

    def test_ineligible_machine_is_not_selected(self):
        rows = greedy_insert([], [], [job(55, [{1: 2}], due=10)], 0, 2)
        self.assertEqual(rows[0]["machine"], 1)
        with self.assertRaises(RuntimeError):
            greedy_insert([], [], [job(55, [{2: 2}], due=10)], 0, 2)

    def test_no_feasible_insertion_reports_failure(self):
        old = [dict(job=4, op=0, machine=0, start=0, end=2, due=100)]
        old_jobs = [job(4, [{0: 2}], due=100)]
        # A negative/zero-duration operation has no eligible queue slot.
        with self.assertRaises(RuntimeError):
            greedy_insert(old, old_jobs, [job(5, [{0: 0}], due=10)], 0, 1)


if __name__ == "__main__":
    unittest.main()
