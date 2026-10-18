"""OP relocation invariants and compatibility with disabled swap settings."""

import copy
import random
import unittest
from unittest.mock import patch

import greedy_insertion as greedy
from tests.test_greedy_insertion import OperationSpec, job


def operation(jid, index, machine, durations, *, old=False, start=0, due=100):
    key = (jid, index)
    end = start + durations[machine]
    return greedy._Op(
        key, jid, index, OperationSpec(durations), due, 0.0, old,
        machine=machine, original_start=start, original_end=end,
        template=dict(job=jid, op=index, machine=machine, start=start, end=end),
    )


def problem(operations, queues, *, t_now=0.0, locked=()):
    ops = {op.key: op for op in operations}
    jobs = {}
    for key in sorted(ops):
        jobs.setdefault(key[0], []).append(key)
    previous, following = {}, {}
    for sequence in jobs.values():
        for index, key in enumerate(sequence):
            previous[key] = sequence[index - 1] if index else None
            following[key] = sequence[index + 1] if index + 1 < len(sequence) else None
    durations = {key: tuple(op.spec.proc_time_on(m) for m in range(len(queues)))
                 for key, op in ops.items()}
    args = dict(ops=ops, jobs=jobs, queues=queues, active=set(ops), locked=set(locked),
                t_now=t_now, n_machines=len(queues), job_prev=previous, job_next=following,
                duration_by_key=durations)
    evaluation, reason = greedy._evaluate(**args)
    if evaluation is None:
        raise AssertionError(reason)
    args.update(current=evaluation, eligible_by_key={
        key: tuple(m for m, duration in enumerate(table) if duration > 0)
        for key, table in durations.items()
    })
    return args


def search(args, **settings):
    return greedy._greedy_relocation_search(
        **args, **{"candidates": 50, "passes": 1, "seed": 0,
                  "continue_on_stagnation": False, **settings})


def candidates(args, limit=50, seed=0):
    return greedy._relocation_moves(
        args["ops"], args["queues"], args["active"], args["locked"],
        args["job_prev"], args["job_next"], args["eligible_by_key"], limit,
        random.Random(seed),
    )


def leap_problem():
    old = [operation(jid, 0, 0, {0: 1}, old=True, start=start)
           for jid, start in ((1, 0), (2, 1), (3, 3), (4, 4))]
    new = operation(9, 0, 0, {0: 1}, due=0)
    return problem([*old, new], [[(1, 0), (2, 0), (9, 0), (3, 0), (4, 0)]])


class RelocationTests(unittest.TestCase):
    def test_candidates_are_distinct_single_op_moves_not_swaps(self):
        args = leap_problem()
        moves = candidates(args)
        self.assertEqual(set(moves), {((9, 0), 0, p) for p in (0, 1, 3, 4)})
        self.assertEqual(len(moves), len(set(moves)))
        self.assertEqual(len(candidates(args, limit=2)), 2)
        self.assertEqual(args["queues"][0], [(1, 0), (2, 0), (9, 0), (3, 0), (4, 0)])
        args["locked"].add((9, 0))
        self.assertEqual(candidates(args), [])

    def test_one_pass_can_move_across_multiple_old_ops_without_reordering_them(self):
        args = leap_problem()
        original = copy.deepcopy(args["queues"])
        ops, queues, result = search(args)
        self.assertEqual(queues[0], [(9, 0), (1, 0), (2, 0), (3, 0), (4, 0)])
        self.assertLess(result["objective"], args["current"]["objective"])
        self.assertEqual(args["queues"], original)
        self.assertEqual([key for key in queues[0] if ops[key].old],
                         [key for key in original[0] if args["ops"][key].old])
        for key in result["machine"]:
            if ops[key].old:
                self.assertEqual(result["machine"][key], args["current"]["machine"][key])
                self.assertGreaterEqual(result["start"][key], args["t_now"])

    def test_cross_machine_relocation_uses_eligible_processing_time(self):
        args = problem([operation(9, 0, 0, {0: 10, 1: 1}, due=0)], [[(9, 0)], [], []])
        self.assertEqual(candidates(args), [((9, 0), 1, 0)])
        _, queues, result = search(args)
        self.assertEqual(queues, [[], [(9, 0)], []])
        self.assertEqual(result["machine"][(9, 0)], 1)
        self.assertEqual(result["end"][(9, 0)] - result["start"][(9, 0)], 1)

    def test_locked_operation_is_never_moved_or_delayed(self):
        args = problem([
            operation(1, 0, 0, {0: 2}, old=True),
            operation(2, 0, 0, {0: 1}, old=True, start=2),
            operation(3, 0, 0, {0: 1}, old=True, start=4),
            operation(9, 0, 0, {0: 1}, due=0),
        ], [[(1, 0), (2, 0), (9, 0), (3, 0)]], t_now=1, locked={(1, 0)})
        self.assertTrue(all(position >= 1 for _, _, position in candidates(args)))
        _, queues, result = search(args)
        self.assertEqual(queues[0], [(1, 0), (9, 0), (2, 0), (3, 0)])
        self.assertEqual((result["start"][(1, 0)], result["end"][(1, 0)]), (0, 2))
        self.assertGreaterEqual(result["start"][(9, 0)], 2)

    def test_candidate_positions_respect_same_machine_job_neighbors(self):
        args = problem([
            operation(9, 0, 0, {0: 1}), operation(9, 1, 0, {0: 1}),
            operation(9, 2, 0, {0: 1}), operation(1, 0, 0, {0: 1}, old=True, start=1),
            operation(2, 0, 0, {0: 1}, old=True, start=3),
        ], [[(9, 0), (1, 0), (9, 1), (2, 0), (9, 2)]])
        middle = [p for key, _, p in candidates(args) if key == (9, 1)]
        self.assertEqual(set(middle), {1, 3})

    def test_dag_cycle_candidate_is_rejected_without_mutating_input(self):
        args = problem([
            operation(1, 0, 0, {0: 1}), operation(1, 1, 1, {1: 1}),
            operation(2, 0, 1, {1: 1}, old=True, start=2),
            operation(2, 1, 0, {0: 1}, old=True, start=3),
        ], [[(1, 0), (2, 1)], [(1, 1), (2, 0)]])
        with patch.object(greedy, "_relocation_moves", return_value=[((1, 0), 0, 1)]):
            ops, queues, result = search(args)
        self.assertIs(ops, args["ops"])
        self.assertIs(queues, args["queues"])
        self.assertIs(result, args["current"])

    def test_zero_candidates_or_passes_skip_search_completely(self):
        args = leap_problem()
        for setting in ({"candidates": 0}, {"passes": 0}):
            with self.subTest(setting=setting), patch.object(greedy, "_relocation_moves") as moves:
                _, queues, result = search(args, **setting)
                moves.assert_not_called()
                self.assertIs(queues, args["queues"])
                self.assertIs(result, args["current"])

    def test_stagnation_stops_or_uses_remaining_passes_as_configured(self):
        args = leap_problem()
        for keep_going, expected in ((False, 1), (True, 3)):
            with patch.object(greedy, "_relocation_moves", return_value=[((9, 0), 0, 2)]) as moves:
                _, queues, result = search(args, passes=3, continue_on_stagnation=keep_going)
                self.assertEqual(moves.call_count, expected)
                self.assertIs(queues, args["queues"])
                self.assertIs(result, args["current"])

    def test_legacy_zero_settings_match_original_greedy_exactly(self):
        new_jobs = [job(9, [{0: 3, 1: 1}, {0: 2}], due=2)]
        baseline = greedy.greedy_insert([], [], new_jobs, 0, 2)
        with patch.object(greedy, "_greedy_relocation_search", side_effect=AssertionError("search ran")):
            for candidates_count, passes in ((0, 0), (0, 50), (50, 0)):
                rows = greedy.greedy_insert([], [], new_jobs, 0, 2, variant="greedy_swap",
                                            swap_candidates=candidates_count, swap_passes=passes)
                self.assertEqual(rows, baseline)
            rows = greedy.greedy_insert([], [], new_jobs, 0, 2, variant="greedy_relocation",
                                        relocation_candidates=0, relocation_passes=0)
            self.assertEqual(rows, baseline)

    def test_legacy_alias_and_new_settings_dispatch_to_same_relocation(self):
        new_jobs = [job(9, [{0: 3, 1: 1}, {0: 2}], due=2)]
        old = greedy.greedy_insert([], [], new_jobs, 0, 2, variant="greedy_swap",
                                   swap_candidates=10, swap_passes=2, swap_seed=5)
        new = greedy.greedy_insert([], [], new_jobs, 0, 2, variant="greedy_relocation",
                                   relocation_candidates=10, relocation_passes=2, relocation_seed=5)
        self.assertEqual(old, new)

    def test_explicit_relocation_zero_takes_priority_over_legacy_defaults(self):
        new_jobs = [job(9, [{0: 2}], due=1)]
        with patch.object(greedy, "_greedy_relocation_search", side_effect=AssertionError("search ran")):
            rows = greedy.greedy_insert([], [], new_jobs, 0, 1, variant="greedy_swap",
                                        swap_candidates=50, swap_passes=50,
                                        relocation_candidates=0, relocation_passes=0)
        self.assertEqual(rows, greedy.greedy_insert([], [], new_jobs, 0, 1))

    def test_relocation_never_worsens_full_greedy_objective_and_is_repeatable(self):
        for seed in range(8):
            rng = random.Random(seed)
            old_jobs = [job(jid, [{m: rng.randint(1, 8) for m in range(3)} for _ in range(2)],
                            due=rng.randint(8, 20)) for jid in (1, 2, 3)]
            new_jobs = [job(jid, [{m: rng.randint(1, 8) for m in range(3)} for _ in range(2)],
                            due=rng.randint(8, 20), arrival=3) for jid in (8, 9)]
            old_rows = greedy.greedy_insert([], [], old_jobs, 0, 3)
            baseline = greedy.greedy_insert(old_rows, old_jobs, new_jobs, 3, 3)
            settings = dict(variant="greedy_relocation", relocation_candidates=12,
                            relocation_passes=3, relocation_seed=seed)
            rows = greedy.greedy_insert(old_rows, old_jobs, new_jobs, 3, 3, **settings)
            repeat = greedy.greedy_insert(old_rows, old_jobs, new_jobs, 3, 3, **settings)
            self.assertEqual(rows, repeat)
            td, mk = greedy._schedule_metrics(rows, old_jobs + new_jobs)
            base_td, base_mk = greedy._schedule_metrics(baseline, old_jobs + new_jobs)
            self.assertLessEqual(td + mk, base_td + base_mk + greedy.OBJECTIVE_EPS)
            by_key = {(r["job"], r["op"]): r for r in rows}
            for old in old_rows:
                after = by_key[(old["job"], old["op"])]
                self.assertEqual(after["machine"], old["machine"])
                if old["start"] < 3:
                    self.assertEqual((after["start"], after["end"]), (old["start"], old["end"]))
                else:
                    self.assertGreaterEqual(after["start"], 3)
            for machine in range(3):
                queue = sorted((r for r in rows if r["machine"] == machine), key=lambda r: r["start"])
                for left, right in zip(queue, queue[1:]):
                    self.assertLessEqual(left["end"], right["start"] + 1e-9)
                self.assertEqual([(r["job"], r["op"]) for r in queue if r["job"] in (1, 2, 3)],
                                 [(r["job"], r["op"]) for r in sorted(old_rows, key=lambda r: r["start"])
                                  if r["machine"] == machine])
            for spec in old_jobs + new_jobs:
                for index in range(len(spec.operations) - 1):
                    self.assertLessEqual(by_key[(spec.job_id, index)]["end"],
                                         by_key[(spec.job_id, index + 1)]["start"] + 1e-9)


if __name__ == "__main__":
    unittest.main()
