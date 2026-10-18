"""Differential checks against the official due-date-only insertion search."""
from __future__ import annotations

import random
import sys
import time
import unittest
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from greedy_insertion import greedy_insert


BENCHMARK_DIR = Path(__file__).parents[1] / "analysis" / "urgent_insertion_benchmark"
_saved_sys_path = list(sys.path)
try:
    if str(BENCHMARK_DIR) not in sys.path:
        sys.path.insert(0, str(BENCHMARK_DIR))
    import optimize_insertion as official  # noqa: E402
    # optimize_insertion imports this helper lazily during incremental search.
    import incremental_evaluation as _official_incremental_evaluation  # noqa: E402,F401
    import test_optimization as official_fixture_tests  # noqa: E402
finally:
    sys.path[:] = _saved_sys_path


@dataclass
class OperationSpec:
    durations: list[float]

    def proc_time_on(self, machine):
        return self.durations[machine]


@dataclass
class JobSpec:
    job_id: int
    operations: list[OperationSpec]
    meta: dict = field(default_factory=dict)


def _runtime_case(seed: int, old_count: int, new_count: int):
    rng = random.Random(seed)
    machines = 3
    old_jobs = []
    old_rows = []
    queues = [[] for _ in range(machines)]
    old_ops = {}
    old_sequences = {}
    machine_by_key = {}

    for index in range(old_count):
        jid = 100 + index * 3
        durations = [float(rng.randint(1, 6)) for _ in range(machines)]
        machine = index % machines
        key = (jid, 0)
        due = 1000.0
        old_ops[key] = official.b.OpSpec(
            key, jid, 0, np.asarray(durations), due, 0.0, True,
            machine, 0.0, 0.0,
        )
        old_sequences[jid] = [key]
        machine_by_key[key] = machine
        queues[machine].append(key)
        old_jobs.append(JobSpec(jid, [OperationSpec(durations)], {"due_date": due}))

    old_rows_by_machine = []
    for machine, queue in enumerate(queues):
        clock = 0.0
        rows = []
        for key in queue:
            duration = float(old_ops[key].pt_by_machine[machine])
            old_ops[key].original_start = clock
            old_ops[key].original_end = clock + duration
            rows.append({"job": key[0], "op": key[1], "machine": machine,
                         "start": clock, "end": clock + duration,
                         "duration": duration, "due": 1000.0})
            clock += duration
        old_rows_by_machine.extend(rows)
    old_rows = old_rows_by_machine

    new_jobs = []
    new_ops = {}
    new_sequences = {}
    new_ids = []
    offset = 0
    for index in range(new_count):
        jid = 1000 + index * 7
        length = 1 + (index % 3)
        due = float(8 + rng.randint(0, 35))
        specs = []
        sequence = []
        for op_idx in range(length):
            durations = [float(rng.randint(1, 5)) if rng.random() > 0.2 else 0.0
                         for _ in range(machines)]
            if not any(durations):
                durations[index % machines] = 1.0
            specs.append(OperationSpec(durations))
            key = (jid, op_idx)
            new_ops[key] = official.b.OpSpec(
                key, jid, op_idx, np.asarray(durations), due, 0.0, False,
            )
            sequence.append(key)
            offset += 1
        new_jobs.append(JobSpec(jid, specs, {"due_date": due, "t_arrive": 0.0}))
        new_sequences[jid] = sequence
        new_ids.append(jid)

    ops = {**old_ops, **new_ops}
    state = official.b.ScheduleState(
        ops=ops,
        job_sequences={**old_sequences, **new_sequences},
        machine_sequences=[list(queue) for queue in queues],
        machine_by_key=machine_by_key,
        active_keys=set(old_ops),
        locked_keys=set(),
        old_keys=set(old_ops),
        new_keys=set(new_ops),
        new_job_ids=new_ids,
        locked_prefix_len=[0] * machines,
        t_cut=0.0,
        n_machines=machines,
    )
    return old_rows, old_jobs, new_jobs, state


def _official_due_date_only(state):
    # Relax only the reference evaluator's old-start floor; keep original
    # assignments/order and locked operation timestamps unchanged.
    state = state.clone()
    state.ops = {key: replace(op, original_start=state.t_cut)
                 if op.is_old and key not in state.locked_keys else op
                 for key, op in state.ops.items()}
    order = sorted(state.new_job_ids,
                   key=lambda jid: (float(state.ops[state.job_sequences[jid][0]].due), jid))
    return official.search(state, job_order=order, lookahead=True, incremental=True)


def _standalone_metrics(rows, jobs):
    by_job = {}
    for row in rows:
        by_job.setdefault(int(row["job"]), []).append(row)
    completion = {jid: max(item["end"] for item in items)
                  for jid, items in by_job.items()}
    due = {int(job.job_id): float(job.meta.get("due_date", float("inf"))) for job in jobs}
    td = sum(max(0.0, completion[jid] - due[jid]) for jid in completion)
    mk = max((row["end"] for row in rows), default=0.0)
    return mk + td, mk, td


def _compare(old_rows, old_jobs, new_jobs, state):
    expected_state, expected = _official_due_date_only(state)
    started = time.perf_counter()
    actual_rows = greedy_insert(old_rows, old_jobs, new_jobs, state.t_cut, state.n_machines)
    elapsed = time.perf_counter() - started
    actual_queues = [[] for _ in range(state.n_machines)]
    for row in actual_rows:
        actual_queues[int(row["machine"])].append((int(row["job"]), int(row["op"])))
    expected_queues = [list(queue) for queue in expected_state.machine_sequences]
    discrepancies = []
    if actual_queues != expected_queues:
        discrepancies.append("machine queue signature")
    actual_by_key = {(int(row["job"]), int(row["op"])): row for row in actual_rows}
    for key in expected_state.active_keys:
        expected_start = expected.start[key]
        if abs(actual_by_key[key]["start"] - expected_start) > 1e-7:
            discrepancies.append(f"start {key}: {actual_by_key[key]['start']} != {expected_start}")
    actual_score = _standalone_metrics(actual_rows, old_jobs + new_jobs)
    expected_score = (2 * expected.objective, expected.mk, expected.td_total)
    if any(abs(left - right) > 1e-7 for left, right in zip(actual_score, expected_score)):
        discrepancies.append(f"score {actual_score} != {expected_score}")
    return discrepancies, elapsed, actual_score, expected_score


class GreedyInsertionParityTests(unittest.TestCase):
    def test_official_test_optimization_fixture(self):
        # The fixture is the small canonical regression case used by the
        # official optimizer tests; this verifies the adapter independently.
        initial = official_fixture_tests.fixture()
        old_jobs = []
        old_rows = []
        old_job_ids = sorted({key[0] for key in initial.old_keys})
        for jid in old_job_ids:
            sequence = initial.job_sequences[jid]
            specs = []
            for key in sequence:
                specs.append(OperationSpec(initial.ops[key].pt_by_machine.tolist()))
                if key in initial.old_keys:
                    op = initial.ops[key]
                    old_rows.append({"job": jid, "op": key[1], "machine": op.original_machine,
                                     "start": op.original_start, "end": op.original_end,
                                     "duration": op.original_end - op.original_start,
                                     "due": op.due})
            old_jobs.append(JobSpec(jid, specs, {"due_date": initial.ops[sequence[0]].due}))
        new_jobs = []
        for jid in initial.new_job_ids:
            sequence = initial.job_sequences[jid]
            specs = [OperationSpec(initial.ops[key].pt_by_machine.tolist()) for key in sequence]
            new_jobs.append(JobSpec(jid, specs, {"due_date": initial.ops[sequence[0]].due,
                                                  "t_arrive": initial.t_cut}))
        discrepancies, _, _, _ = _compare(old_rows, old_jobs, new_jobs, initial)
        self.assertEqual(discrepancies, [])

    def test_multiple_seeded_cases_and_moderate_runtime(self):
        reports = []
        for seed in (1, 7, 19, 43):
            case = _runtime_case(seed, 40, 5)
            discrepancies, elapsed, actual, expected = _compare(*case)
            reports.append((seed, elapsed, discrepancies, actual, expected))
            self.assertEqual(discrepancies, [], reports[-1])
        print("GREEDY_PARITY", reports)


if __name__ == "__main__":
    unittest.main()
