"""Focused regression tests for the direct insertion GA."""
import copy
import random
import unittest
from unittest.mock import patch

import insertion_search_ga as ga
import optimize_insertion as o
from test_optimization import fixture


def cycle_fixture():
    """Old A -> B and new X -> Y; machine edges can close B -> X -> Y -> A."""
    b = o.b
    a, b_key, x, y = (0, 0), (0, 1), (1, 0), (1, 1)
    ops = {
        a: b.OpSpec(a, 0, 0, b.np.array([1, 0]), 10, 0, True, 0, 1, 2),
        b_key: b.OpSpec(b_key, 0, 1, b.np.array([0, 1]), 10, 0, True, 1, 2, 3),
        x: b.OpSpec(x, 1, 0, b.np.array([0, 1]), 10, 0, False),
        y: b.OpSpec(y, 1, 1, b.np.array([1, 0]), 10, 0, False),
    }
    old = {a, b_key}
    return b.ScheduleState(ops, {0: [a, b_key], 1: [x, y]}, [[a], [b_key]],
                           {a: 0, b_key: 1}, old.copy(), set(), old,
                           {x, y}, [1], [0, 0], 0, 2)


def cross_job_cycle_fixture():
    """Two new jobs form A -> B -> C -> D -> A across two machines."""
    b = o.b
    a, b_key, c, d = (1, 0), (1, 1), (2, 0), (2, 1)
    ops = {
        a: b.OpSpec(a, 1, 0, b.np.array([1, 0]), 10, 0, False),
        b_key: b.OpSpec(b_key, 1, 1, b.np.array([0, 1]), 10, 0, False),
        c: b.OpSpec(c, 2, 0, b.np.array([0, 1]), 10, 0, False),
        d: b.OpSpec(d, 2, 1, b.np.array([1, 0]), 10, 0, False),
    }
    new = {a, b_key, c, d}
    return b.ScheduleState(
        ops, {1: [a, b_key], 2: [c, d]}, [[], []], {}, set(), set(), set(),
        new, [1, 2], [0, 0], 0, 2,
    )


class GAInsertionTests(unittest.TestCase):
    def assert_schedule(self, initial, state, evaluation, weights=(.5, .5)):
        self.assertTrue(evaluation.feasible, evaluation.reason)
        self.assertEqual(state.active_keys, initial.old_keys | initial.new_keys)
        flattened = [key for seq in state.machine_sequences for key in seq]
        self.assertCountEqual(flattened, state.active_keys)
        for m, seq in enumerate(state.machine_sequences):
            self.assertEqual([key for key in seq if key in initial.old_keys],
                             [key for key in initial.machine_sequences[m]
                              if key in initial.old_keys])
            prefix = initial.locked_prefix_len[m]
            self.assertEqual(seq[:prefix], initial.machine_sequences[m][:prefix])
            for key in seq:
                self.assertEqual(state.machine_by_key[key], m)
                self.assertGreater(state.ops[key].pt_by_machine[m], 0)
        for key in initial.old_keys:
            op = initial.ops[key]
            self.assertEqual(state.machine_by_key[key], initial.machine_by_key[key])
            self.assertGreaterEqual(evaluation.start[key], op.original_start)
        for key in initial.locked_keys:
            self.assertEqual(evaluation.start[key], initial.ops[key].original_start)
            self.assertEqual(evaluation.end[key], initial.ops[key].original_end)
        oracle = o.ORACLE(state, *weights)
        self.assertTrue(oracle.feasible, oracle.reason)
        for field in ('start', 'end', 'machine', 'completion', 'mk',
                      'td_old', 'td_new', 'td_total', 'objective'):
            self.assertEqual(getattr(evaluation, field), getattr(oracle, field), field)

    def test_repair_sorts_only_within_job_machine_and_preserves_priorities(self):
        initial = fixture()
        for key in [(2, 2), (3, 0)]:
            initial.ops[key] = o.b.OpSpec(
                key, key[0], key[1], o.b.np.array([2, 3]), 3, 1, False)
            initial.new_keys.add(key)
        initial.job_sequences[2].append((2, 2))
        initial.job_sequences[3] = [(3, 0)]
        initial.new_job_ids.append(3)
        problem = ga.Problem(initial)
        genes = [ga.Gene(0, 2, .8), ga.Gene(1, 2, .1),
                 ga.Gene(0, 1, .6), ga.Gene(0, 2, .3)]
        before = genes.copy()
        repaired = problem.repair(genes)
        self.assertEqual(repaired, (ga.Gene(0, 1, .8), ga.Gene(1, 2, .1),
                                    ga.Gene(0, 2, .6), ga.Gene(0, 2, .3)))
        self.assertEqual(genes, before)
        self.assertEqual(problem.repair(repaired), repaired)

    def test_bucket_priorities_compete_across_jobs_not_within_job(self):
        initial = fixture()
        key = (3, 0)
        initial.ops[key] = o.b.OpSpec(key, 3, 0, o.b.np.array([2, 3]), 3, 1, False)
        initial.new_keys.add(key)
        initial.new_job_ids.append(3)
        initial.job_sequences[3] = [key]
        problem = ga.Problem(initial)
        for priorities, expected in [
            ((.8, .1, .5), [(3, 0), (2, 0), (2, 1)]),
            ((.2, .8, .5), [(2, 0), (3, 0), (2, 1)]),
        ]:
            with self.subTest(priorities=priorities):
                child = problem.decode(problem.repair(
                    tuple(ga.Gene(0, 1, p) for p in priorities)))
                self.assertEqual(child.state.machine_sequences[0],
                                 [(0, 0), *expected, (1, 1)])
                self.assert_schedule(initial, child.state, child.evaluation)

    def test_cross_machine_cycle_survives_gap_sort_and_is_detected(self):
        problem = ga.Problem(cycle_fixture())
        genes = (ga.Gene(1, 1, .2), ga.Gene(0, 0, .7))
        self.assertEqual(problem.repair(genes), genes)
        child = problem.decode(genes)
        self.assertEqual(child.state.machine_sequences, [[(1, 1), (0, 0)],
                                                        [(0, 1), (1, 0)]])
        self.assertFalse(child.evaluation.feasible)
        self.assertEqual(child.evaluation.reason, 'cycle')
        self.assertFalse(o.ORACLE(child.state, .5, .5).feasible)
        self.assertCountEqual(problem.cycle_indices(child.state), [0, 1])
        self.assertTrue(any(edge[2] == 'machine' for edge in problem.cycle_edges(child.state)))
        repaired = problem.repair_cycle(child)
        self.assertIsNotNone(repaired)
        self.assert_schedule(problem.initial, repaired.state, repaired.evaluation)
        feasible = problem.decode((ga.Gene(1, 1, .2), ga.Gene(0, 1, .7)))
        self.assertEqual(problem.cycle_indices(feasible.state), [])
        self.assert_schedule(problem.initial, feasible.state, feasible.evaluation)

    def test_cycle_edge_repair_reverses_cross_job_machine_order(self):
        initial = cross_job_cycle_fixture()
        problem = ga.Problem(initial)
        genes = (
            ga.Gene(0, 0, .8),  # A on M1
            ga.Gene(1, 0, .1),  # B before C on M2
            ga.Gene(1, 0, .9),
            ga.Gene(0, 0, .1),  # D before A on M1
        )
        child = problem.decode(problem.repair(genes))
        self.assertFalse(child.evaluation.feasible)
        self.assertEqual(child.evaluation.reason, 'cycle')
        self.assertTrue(any(edge[2] == 'machine' for edge in problem.cycle_edges(child.state)))
        repaired = problem.repair_cycle(child)
        self.assertIsNotNone(repaired)
        self.assert_schedule(initial, repaired.state, repaired.evaluation)
        self.assertEqual(problem.cycle_indices(repaired.state), [])

    def test_random_initialization_and_solve_preserve_backbone_and_match_oracle(self):
        initial = fixture()
        problem = ga.Problem(initial)
        with patch.object(o, 'search', side_effect=AssertionError('No greedy seeding')):
            for seed in range(12):
                with self.subTest(seed=seed):
                    child = problem.random_feasible(random.Random(seed))
                    self.assertEqual(problem.repair(child.genes), child.genes)
                    self.assert_schedule(initial, child.state, child.evaluation)
                    state, evaluation, stats = ga.solve(
                        initial, seed, population_size=6, generations=4)
                    self.assert_schedule(initial, state, evaluation)
                    self.assertEqual(stats['initialization'], 'random_topological_no_greedy')

    def test_seed_is_deterministic(self):
        problem = ga.Problem(fixture())
        a = problem.random_feasible(random.Random(37))
        b = problem.random_feasible(random.Random(37))
        self.assertEqual(a.genes, b.genes)
        self.assertEqual(o.signature(a.state), o.signature(b.state))
        self.assertEqual(a.evaluation, b.evaluation)
        first = ga.solve(fixture(), 37, population_size=7, generations=6)
        second = ga.solve(fixture(), 37, population_size=7, generations=6)
        self.assertEqual(o.signature(first[0]), o.signature(second[0]))
        self.assertEqual(first[1:], second[1:])

    def test_fixed_objective_weights(self):
        initial = fixture()
        problem = ga.Problem(initial)
        child = problem.random_feasible(random.Random(9))
        self.assert_schedule(
            initial, child.state, child.evaluation,
            (ga.FITNESS_MK_WEIGHT, ga.FITNESS_TD_WEIGHT),
        )
        state, evaluation, stats = ga.solve(
            initial, 9, population_size=5, generations=3
        )
        self.assert_schedule(
            initial, state, evaluation,
            (ga.FITNESS_MK_WEIGHT, ga.FITNESS_TD_WEIGHT),
        )
        self.assertAlmostEqual(
            evaluation.objective,
            ga.FITNESS_MK_WEIGHT * evaluation.mk
            + ga.FITNESS_TD_WEIGHT * evaluation.td_total,
        )
        self.assertEqual(stats['mk_weight'], .5)
        self.assertEqual(stats['td_weight'], .5)
        self.assertEqual(stats['history'][-1]['best_objective'], evaluation.objective)

    def test_objective_minmax_selection_weights(self):
        class Item:
            def __init__(self, objective):
                self.evaluation = type('Evaluation', (), {'objective': objective})()

        weights = ga._objective_selection_weights([Item(2), Item(5), Item(8)])
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])
        self.assertEqual(ga._objective_selection_weights([Item(4), Item(4)]), [1.0, 1.0])

    def test_exact_population_and_generation_budget_including_no_new_operations(self):
        for no_new in [False, True]:
            for generations in [0, 4]:
                with self.subTest(no_new=no_new, generations=generations):
                    initial = fixture()
                    if no_new:
                        initial.ops = {k: v for k, v in initial.ops.items() if k in initial.old_keys}
                        initial.job_sequences.pop(2)
                        initial.new_keys.clear()
                        initial.new_job_ids.clear()
                    original = ga.Problem.random_feasible
                    with patch.object(ga.Problem, 'random_feasible', autospec=True,
                                      side_effect=original) as initialize, \
                            patch.object(
                                ga.Problem, 'mutate', autospec=True,
                                side_effect=lambda problem, genes, rng, indices=None, force_one=False: genes,
                            ):
                        state, evaluation, stats = ga.solve(
                            initial, 4, population_size=7, generations=generations,
                            elite_count=2, crossover_rate=0)
                    self.assertEqual(initialize.call_count, 7)
                    self.assertEqual(stats['population_size'], 7)
                    self.assertEqual(stats['generations'], generations)
                    self.assertEqual(stats['offspring'], 5 * generations)
                    self.assertEqual(stats['evaluations'], 7 + 5 * generations)
                    self.assertEqual(stats['parent_fallbacks'], 0)
                    self.assertEqual([h['generation'] for h in stats['history']],
                                     list(range(generations + 1)))
                    self.assertTrue(all(1 <= h['unique_schedules'] <= 7 for h in stats['history']))
                    self.assert_schedule(initial, state, evaluation)
                    if no_new:
                        self.assertEqual(o.signature(state), o.signature(initial))
                        self.assertTrue(all(h['unique_schedules'] == 1 for h in stats['history']))

    def test_failed_mutation_repairs_fall_back_to_feasible_parent(self):
        initial = cycle_fixture()
        cyclic = (ga.Gene(1, 1, .2), ga.Gene(0, 0, .7))
        with patch.object(ga.Problem, 'repair_cycle', autospec=True,
                          return_value=None), \
                patch.object(ga.Problem, 'mutate', autospec=True,
                             return_value=cyclic) as mutate:
            state, evaluation, stats = ga.solve(
                initial, 5, population_size=4, generations=2,
                crossover_rate=0, repair_attempts=2,
                elite_count=1)
        self.assert_schedule(initial, state, evaluation)
        self.assertEqual(stats['offspring'], 6)
        self.assertEqual(stats['initially_infeasible'], 6)
        self.assertEqual(stats['mutation_repair_attempts'], 12)
        self.assertEqual(stats['mutation_repair_success'], 0)
        self.assertEqual(stats['parent_fallbacks'], 6)
        self.assertEqual(stats['cycle_edge_repair_cases'], 6)
        self.assertEqual(stats['cycle_edge_repair_success'], 0)
        self.assertEqual(stats['evaluations'], 4 + 6 * 3)
        self.assertEqual(mutate.call_count, 18)
        targeted = [call for call in mutate.call_args_list if len(call.args) >= 4]
        self.assertEqual(len(targeted), 12)
        for call in targeted:
            self.assertEqual(call.args[1], cyclic)
            self.assertCountEqual(call.args[3], [0, 1])

    def test_infeasible_crossover_uses_cycle_edge_repair(self):
        initial = cycle_fixture()
        problem = ga.Problem(initial)
        parent = problem.decode((ga.Gene(1, 1, .2), ga.Gene(0, 1, .7)))
        mate = problem.decode((ga.Gene(1, 0, .2), ga.Gene(0, 0, .7)))
        for individual in [parent, mate]:
            self.assert_schedule(initial, individual.state, individual.evaluation)
        before = [(o.signature(ind.state), ind.genes, copy.deepcopy(ind.evaluation))
                  for ind in [parent, mate]]
        cyclic = (parent.genes[0], mate.genes[1])
        def mutate_for_cycle(problem, genes, rng, indices=None, force_one=False):
            return cyclic if indices is not None else genes

        with patch.object(ga.Problem, 'random_feasible', side_effect=[parent, mate]), \
                patch.object(random.Random, 'choices', side_effect=[[parent], [mate]]), \
                patch.object(random.Random, 'random', side_effect=[0, 0, .9, .9]), \
                patch.object(ga.Problem, 'mutate', autospec=True,
                             side_effect=mutate_for_cycle) as mutate:
            state, evaluation, stats = ga.solve(
                initial, 3, population_size=2, generations=1,
                crossover_rate=1, repair_attempts=2,
                elite_count=1)
        self.assert_schedule(initial, state, evaluation)
        self.assertEqual(stats['initially_infeasible'], 1)
        self.assertEqual(stats['cycle_edge_repair_cases'], 1)
        self.assertEqual(stats['cycle_edge_repair_success'], 1)
        self.assertEqual(stats['mutation_repair_attempts'], 0)
        self.assertEqual(stats['mutation_repair_success'], 0)
        self.assertEqual(stats['parent_fallbacks'], 0)
        self.assertEqual(stats['gap_repair_changed'], 0)
        self.assertEqual(stats['gap_repair_success'], 0)
        self.assertGreater(stats['evaluations'], 3)
        self.assertEqual(mutate.call_count, 1)
        targeted = [call for call in mutate.call_args_list if len(call.args) >= 4]
        self.assertEqual(len(targeted), 0)
        self.assertEqual(before, [(o.signature(ind.state), ind.genes, ind.evaluation)
                                  for ind in [parent, mate]])

    def test_input_state_and_parent_individual_are_not_mutated(self):
        initial = fixture()
        before = copy.deepcopy(initial)
        problem = ga.Problem(initial)
        parent = problem.random_feasible(random.Random(2))
        parent_before = copy.deepcopy(parent)
        for seed in range(20):
            child_genes = problem.repair(problem.mutate(parent.genes, random.Random(seed)))
            problem.decode(child_genes)
        ga.solve(initial, 2, population_size=6, generations=5)
        self.assertEqual(parent.genes, parent_before.genes)
        self.assertEqual(parent.evaluation, parent_before.evaluation)
        for actual, expected in [(initial, before), (parent.state, parent_before.state)]:
            for field in vars(expected):
                if field != 'ops':
                    self.assertEqual(getattr(actual, field), getattr(expected, field), field)
            self.assertEqual(set(actual.ops), set(expected.ops))
            for key, op in expected.ops.items():
                for field, value in vars(op).items():
                    if field == 'pt_by_machine':
                        o.b.np.testing.assert_array_equal(actual.ops[key].pt_by_machine, value)
                    else:
                        self.assertEqual(getattr(actual.ops[key], field), value)


if __name__ == '__main__':
    unittest.main(argv=['test_ga_insertion'])
