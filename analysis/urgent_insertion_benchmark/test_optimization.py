"""Small exact regression checks, including cycles and frozen operations."""
import itertools
import unittest

import optimize_insertion as o


def fixture():
    b = o.b
    specs = [((0, 0), 0, 0, 2), ((0, 1), 1, 3, 5),
             ((1, 0), 1, 0, 3), ((1, 1), 0, 3, 5)]
    ops = {k: b.OpSpec(k, k[0], k[1], b.np.array([e-s, e-s]), 6, 0,
                       True, m, s, e) for k, m, s, e in specs}
    for k in [(2, 0), (2, 1)]:
        ops[k] = b.OpSpec(k, 2, k[1], b.np.array([2, 3]), 3, 1, False)
    old = {k for k, *_ in specs}
    return b.ScheduleState(ops, {j: [(j, 0), (j, 1)] for j in range(3)},
                           [[(0, 0), (1, 1)], [(1, 0), (0, 1)]],
                           {k: m for k, m, *_ in specs}, old.copy(),
                           {(0, 0), (1, 0)}, old, {(2, 0), (2, 1)}, [2], [1, 1], 1, 2)


class OptimizationTests(unittest.TestCase):
    def test_insertion_clone_does_not_mutate_parent(self):
        initial = fixture()
        signature = o.signature(initial)
        active = initial.active_keys.copy()
        assignment = initial.machine_by_key.copy()
        child = o.insertion_clone(initial)
        child.insert_new_op((2, 0), 0, 1)
        self.assertEqual(signature, o.signature(initial))
        self.assertEqual(active, initial.active_keys)
        self.assertEqual(assignment, initial.machine_by_key)

    def test_gap_signature(self):
        initial = fixture()
        a, c = initial.clone(), initial.clone()
        a.insert_new_op((2, 0), 0, 1)
        c.insert_new_op((2, 0), 0, 2)
        self.assertEqual(o.b._state_signature(a), o.b._state_signature(c))
        self.assertNotEqual(o.signature(a), o.signature(c))

    def test_oracle_all_positions_including_invalid(self):
        initial = fixture()
        feasible = invalid = 0
        for m1, m2 in itertools.product(range(2), repeat=2):
            for p1 in range(3):
                a = initial.clone()
                a.insert_new_op((2, 0), m1, p1)
                for p2 in range(len(a.machine_sequences[m2]) + 1):
                    c = a.clone()
                    c.insert_new_op((2, 1), m2, p2)
                    actual, expected = o.fast_evaluate(c), o.ORACLE(c, .5, .5)
                    self.assertEqual(actual.feasible, expected.feasible)
                    if actual.feasible:
                        feasible += 1
                        self.assertEqual(actual.start, expected.start)
                        self.assertEqual(actual.end, expected.end)
                        self.assertEqual(actual.objective, expected.objective)
                    else:
                        invalid += 1
        self.assertGreater(feasible, 0)
        self.assertGreater(invalid, 0)

    def test_variants_keep_backbone(self):
        from insertion_search_variants import solve_variant
        for method in ['portfolio', 'portfolio_local', 'portfolio_escape', 'screen_local', 'beam_local']:
            initial = fixture()
            state, evaluation = solve_variant(initial, method, 1)
            o.audit(initial, state, evaluation)

    def test_incremental_matches_full(self):
        from incremental_evaluation import prepare
        initial = fixture()
        for m in range(2):
            for p in range(3):
                first = initial.clone()
                first.insert_new_op((2, 0), m, p)
                current = o.fast_evaluate(first)
                if not current.feasible:
                    continue
                evaluate_slot = prepare(first, current, (2, 1), o.b.Evaluation)
                for machine in range(2):
                    for position in range(len(first.machine_sequences[machine]) + 1):
                        child = first.clone()
                        child.insert_new_op((2, 1), machine, position)
                        expected = o.ORACLE(child, .5, .5)
                        actual = evaluate_slot(machine, position)
                        self.assertEqual(actual.feasible, expected.feasible)
                        if actual.feasible:
                            self.assertEqual(actual.start, expected.start)
                            self.assertEqual(actual.objective, expected.objective)


if __name__ == '__main__':
    unittest.main(argv=['test_optimization'])
