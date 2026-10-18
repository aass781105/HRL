"""Removing a common score factor must not change the lower-level policy."""

import random
import unittest
from unittest.mock import patch

import greedy_insertion as greedy
from tests.test_greedy_insertion import job
from tests.test_greedy_relocation import leap_problem, search


class GreedyObjectiveScaleTests(unittest.TestCase):
    def test_full_and_incremental_evaluations_use_sum_objective(self):
        original = greedy._prepare_incremental_evaluator
        candidate_objectives = []

        def checked_incremental(*args, **kwargs):
            evaluate = original(*args, **kwargs)

            def checked(machine, position):
                result, reason = evaluate(machine, position)
                if result is not None:
                    self.assertEqual(result["objective"], result["mk"] + result["td"])
                    candidate_objectives.append(result["objective"])
                return result, reason

            return checked

        with patch.object(greedy, "_prepare_incremental_evaluator", checked_incremental):
            greedy.greedy_insert([], [], [job(1, [{0: 4, 1: 2}, {0: 3}], due=1)], 0, 2)
        self.assertTrue(candidate_objectives)
        args = leap_problem()
        self.assertEqual(args["current"]["objective"], args["current"]["mk"] + args["current"]["td"])

    def test_whole_schedule_matches_previous_scoring_for_all_modes(self):
        def previous_score(evaluation, ops, jobs, new_ids, active, t_now,
                           min_duration_by_key, *, score_mode="objective", duration_by_key=None):
            value = evaluation["td"] if score_mode == "td" else 0.5 * (evaluation["mk"] + evaluation["td"])
            for jid in new_ids:
                sequence = jobs[jid]
                pending = [key for key in sequence if key not in active]
                if not pending:
                    continue
                completion = evaluation["completion"].get(jid, t_now)
                projected = completion + sum(min_duration_by_key[key] for key in pending)
                if score_mode == "lookahead" and duration_by_key is not None:
                    next_key = pending[0]
                    earliest = float("inf")
                    for machine, duration in enumerate(duration_by_key[next_key]):
                        if duration <= 0:
                            continue
                        tail = max((evaluation["end"][key] for key, m in evaluation["machine"].items()
                                    if m == machine), default=t_now)
                        earliest = min(earliest, max(completion, tail, t_now, ops[next_key].arrival) + duration)
                    if earliest < float("inf"):
                        projected = earliest + sum(min_duration_by_key[key] for key in pending[1:])
                due = ops[sequence[0]].due
                current_td = max(0.0, completion - due) if jid in evaluation["completion"] else 0.0
                delta = max(0.0, projected - due) - current_td
                value += delta if score_mode in {"td", "lookahead"} else 0.5 * delta
            return value, evaluation["mk"], evaluation["td"]

        evaluate = greedy._evaluate
        prepare = greedy._prepare_incremental_evaluator

        def half_objective(result):
            evaluation, reason = result
            return (dict(evaluation, objective=evaluation["objective"] / 2)
                    if evaluation is not None else None), reason

        def previous_evaluate(*args, **kwargs):
            return half_objective(evaluate(*args, **kwargs))

        def previous_prepare(*args, **kwargs):
            candidate = prepare(*args, **kwargs)
            return lambda machine, position: half_objective(candidate(machine, position))

        for seed in range(8):
            rng = random.Random(seed)
            old_jobs = [job(jid, [{m: rng.randint(1, 8) for m in range(3)} for _ in range(2)],
                            due=rng.randint(8, 22)) for jid in (1, 2, 3)]
            new_jobs = [job(jid, [{m: rng.randint(1, 8) for m in range(3)} for _ in range(3)],
                            due=rng.randint(5, 20), arrival=3) for jid in (8, 9)]
            old = greedy.greedy_insert([], [], old_jobs, 0, 3)
            for variant in ("baseline", "td_delta", "lookahead", "greedy_relocation"):
                settings = dict(variant=variant, relocation_candidates=12,
                                relocation_passes=3, relocation_seed=seed)
                current = greedy.greedy_insert(old, old_jobs, new_jobs, 3, 3, **settings)
                with patch.object(greedy, "_score", previous_score), \
                        patch.object(greedy, "_evaluate", previous_evaluate), \
                        patch.object(greedy, "_prepare_incremental_evaluator", previous_prepare), \
                        patch.object(greedy, "OBJECTIVE_EPS", greedy.EPS):
                    previous = greedy.greedy_insert(old, old_jobs, new_jobs, 3, 3, **settings)
                self.assertEqual(current, previous, (seed, variant))

    def test_pending_work_score_is_scaled_consistently(self):
        args = leap_problem()
        op = args["ops"][(9, 0)]
        pending = greedy._Op((9, 1), 9, 1, op.spec, 0, 0, False)
        ops = {**args["ops"], pending.key: pending}
        jobs = {**args["jobs"], 9: [(9, 0), (9, 1)]}
        evaluation = dict(args["current"])
        score = greedy._score(evaluation, ops, jobs, [9], args["active"], 0,
                               {key: 1 for key in ops})
        self.assertEqual(score[0], evaluation["mk"] + evaluation["td"] + 1)

    def test_relocation_improvement_tolerance_scales_with_objective(self):
        args = leap_problem()
        candidate = dict(args["current"], objective=args["current"]["objective"] - 1.5e-9)
        with patch.object(greedy, "_relocation_moves", return_value=[((9, 0), 0, 0)]), \
                patch.object(greedy, "_evaluate", return_value=(candidate, "")):
            _, _, result = search(args)
        self.assertIs(result, args["current"])


if __name__ == "__main__":
    unittest.main()
