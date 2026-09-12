"""Regression tests for fixed-backbone Tabu Search insertion."""

import unittest

import insertion_search_tabu as tabu
import optimize_insertion as o
from test_optimization import fixture


class TabuInsertionTests(unittest.TestCase):
    def test_tabu_walk_preserves_backbone_and_can_accept_worse_moves(self):
        initial = fixture()
        before_signature = o.signature(initial)
        before_active = initial.active_keys.copy()

        state, evaluation, stats = tabu.solve(
            initial,
            seed=1,
            iterations=12,
            tabu_tenure=4,
            max_candidate_moves=60,
            op_sample=4,
            position_cap=6,
        )

        o.audit(initial, state, evaluation)
        self.assertEqual(o.signature(initial), before_signature)
        self.assertEqual(initial.active_keys, before_active)
        self.assertEqual(stats["objective"], "0.5 * MK + 0.5 * TD")
        self.assertEqual(stats["position_selection"], "random")
        self.assertEqual(stats["iterations_completed"], 12)
        self.assertGreater(stats["candidate_evaluations"], 1)
        self.assertGreater(stats["tabu_rejections"], 0)
        self.assertGreater(stats["accepted_worse_moves"], 0)

    def test_seed_is_deterministic(self):
        first = tabu.solve(
            fixture(),
            seed=7,
            iterations=8,
            tabu_tenure=3,
            max_candidate_moves=40,
            op_sample=3,
            position_cap=5,
        )
        second = tabu.solve(
            fixture(),
            seed=7,
            iterations=8,
            tabu_tenure=3,
            max_candidate_moves=40,
            op_sample=3,
            position_cap=5,
        )
        self.assertEqual(o.signature(first[0]), o.signature(second[0]))
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])

    def test_random_position_shortlist_is_deterministic_and_audited(self):
        initial = fixture()
        first = tabu.solve(
            initial,
            seed=7,
            iterations=8,
            tabu_tenure=3,
            max_candidate_moves=40,
            op_sample=3,
            position_cap=5,
            position_selection="random",
        )
        second = tabu.solve(
            initial,
            seed=7,
            iterations=8,
            tabu_tenure=3,
            max_candidate_moves=40,
            op_sample=3,
            position_cap=5,
            position_selection="random",
        )

        o.audit(initial, first[0], first[1])
        self.assertEqual(o.signature(first[0]), o.signature(second[0]))
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[2]["position_selection"], "random")

    def test_no_new_operations_returns_old_backbone(self):
        initial = fixture()
        initial.ops = {key: value for key, value in initial.ops.items() if key in initial.old_keys}
        initial.job_sequences.pop(2)
        initial.new_keys.clear()
        initial.new_job_ids.clear()

        state, evaluation, stats = tabu.solve(initial, seed=3, iterations=10)

        o.audit(initial, state, evaluation)
        self.assertEqual(o.signature(state), o.signature(initial))
        self.assertEqual(stats["iterations_completed"], 0)

    def test_variant_dispatch_exposes_tabu_method(self):
        from insertion_search_variants import solve_variant

        initial = fixture()
        state, evaluation = solve_variant(initial, "tabu_insertion", 2)
        o.audit(initial, state, evaluation)

        state, evaluation = solve_variant(initial, "tabu_insertion_random_shortlist", 2)
        o.audit(initial, state, evaluation)


if __name__ == "__main__":
    unittest.main(argv=["test_tabu_insertion"])
