"""Tabu Search for fixed-backbone new-job insertion."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from typing import Any


# Reuse the runner's module when invoked as a script rather than importing it twice.
o = sys.modules.get("__main__")
if not hasattr(o, "fast_evaluate"):
    import optimize_insertion as o


EPSILON = 1e-8


@dataclass
class _Candidate:
    state: Any
    evaluation: Any
    objective: float
    target_tabu_key: tuple[Any, ...]
    reverse_tabu_key: tuple[Any, ...]
    order: int


def _remove_new_op(state: Any, key: Any) -> tuple[Any, int, int]:
    """Return a copy with one new OP removed and its old queue location."""
    removed = o.insertion_clone(state)
    machine = int(removed.machine_by_key.pop(key))
    queue = removed.machine_sequences[machine]
    position = queue.index(key)
    queue.pop(position)
    removed.active_keys.remove(key)
    return removed, machine, position


def _location_token(state: Any, machine: int, position: int) -> tuple[Any, ...]:
    """Describe an insertion slot using stable old-backbone and queue anchors.

    Absolute queue positions change when other new operations move. The number
    of old operations before the slot and its neighboring queue keys are much
    more useful for recognizing a reverse move.
    """
    queue = state.machine_sequences[int(machine)]
    gap = sum(key in state.old_keys for key in queue[:position])
    before = queue[position - 1] if position else None
    after = queue[position] if position < len(queue) else None
    return int(machine), int(gap), before, after


def _candidate_sort_key(candidate: _Candidate) -> tuple[float, float, float, int]:
    evaluation = candidate.evaluation
    return (
        float(candidate.objective),
        float(evaluation.mk),
        float(evaluation.td_total),
        int(candidate.order),
    )


def _all_candidate_positions(state: Any, key: Any) -> list[tuple[int, int]]:
    """Return every legal insertion position without the proxy shortlist."""
    finder = getattr(o, "_candidate_positions", None)
    if finder is None:
        finder = o.b._candidate_positions
    return finder(state, key, 0)


def _random_shortlist(
    state: Any,
    key: Any,
    current: Any,
    limit: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Sample legal positions uniformly instead of ranking a proxy score."""
    del current
    positions = _all_candidate_positions(state, key)
    if not limit or len(positions) <= int(limit):
        return positions
    return sorted(rng.sample(positions, int(limit)))


def solve(
    initial: Any,
    seed: int,
    *,
    iterations: int = 100,
    tabu_tenure: int = 10,
    max_candidate_moves: int = 150,
    op_sample: int = 20,
    position_cap: int = 8,
    position_selection: str = "random",
) -> tuple[Any, Any, dict[str, Any]]:
    """Run Tabu Search from the audited greedy insertion solution.

    The old machine assignment/order is never changed. A move removes one
    active new operation and reinserts it into a legal machine queue position.
    The evaluator remains the fixed 0.5 MK + 0.5 TD evaluator used by the
    insertion benchmark. ``position_selection='random'`` replaces the
    finish/delay shortlist ranking with uniform sampling of legal positions.
    """
    values = {
        "iterations": iterations,
        "tabu_tenure": tabu_tenure,
        "max_candidate_moves": max_candidate_moves,
        "op_sample": op_sample,
        "position_cap": position_cap,
    }
    if any(int(value) < 0 for value in values.values()):
        raise ValueError("Tabu Search limits must be nonnegative.")
    if int(tabu_tenure) < 0:
        raise ValueError("tabu_tenure must be nonnegative.")
    position_selection = str(position_selection).lower()
    if position_selection not in {"proxy", "random"}:
        raise ValueError("position_selection must be 'proxy' or 'random'.")

    # The greedy solution is a strong, reproducible starting point, while the
    # tabu walk is allowed to accept worsening moves after initialization.
    from insertion_search_variants import incremental_multistart, relocate

    construction = incremental_multistart(initial, int(seed))
    current_state, current_evaluation = relocate(construction, int(seed))
    if not current_evaluation.feasible:
        raise RuntimeError("Greedy initialization returned an infeasible solution.")

    best_state = current_state.clone()
    best_evaluation = current_evaluation
    rng = random.Random(int(seed) ^ 0x5EEDBEEF)
    position_rng = random.Random(int(seed) ^ 0x51A7BEEF)
    tabu_until: dict[tuple[Any, ...], int] = {}

    stats: dict[str, Any] = {
        "initialization": "greedy_multistart_relocate",
        "objective": "0.5 * MK + 0.5 * TD",
        "iterations_requested": int(iterations),
        "iterations_completed": 0,
        "tabu_tenure": int(tabu_tenure),
        "max_candidate_moves": int(max_candidate_moves),
        "op_sample": int(op_sample),
        "position_cap": int(position_cap),
        "position_selection": position_selection,
        "candidate_evaluations": 1,
        "feasible_candidates": 0,
        "admissible_candidates": 0,
        "tabu_rejections": 0,
        "aspiration_overrides": 0,
        "forced_tabu_moves": 0,
        "accepted_worse_moves": 0,
        "best_iteration": 0,
        "initial_objective": float(current_evaluation.objective),
        "best_objective": float(best_evaluation.objective),
        "history": [],
    }

    for iteration in range(int(iterations)):
        keys = sorted(key for key in current_state.new_keys if key in current_state.active_keys)
        rng.shuffle(keys)
        if op_sample:
            keys = keys[: min(int(op_sample), len(keys))]
        if not keys:
            break

        all_feasible: list[_Candidate] = []
        admissible: list[_Candidate] = []
        evaluated_this_iteration = 0
        order = 0
        stop_generation = False

        for key in keys:
            removed, old_machine, old_position = _remove_new_op(current_state, key)
            partial = o.fast_evaluate(removed)
            if not partial.feasible:
                continue
            old_token = _location_token(removed, old_machine, old_position)

            if position_selection == "random":
                positions = _random_shortlist(
                    removed, key, partial, int(position_cap), position_rng
                )
            else:
                positions = o.shortlist(removed, key, partial, int(position_cap))

            for machine, position in positions:
                if int(machine) == old_machine and int(position) == old_position:
                    continue
                if max_candidate_moves and evaluated_this_iteration >= int(max_candidate_moves):
                    stop_generation = True
                    break

                evaluated_this_iteration += 1
                child = o.insertion_clone(removed)
                child.insert_new_op(key, int(machine), int(position))
                evaluation = o.fast_evaluate(child)
                stats["candidate_evaluations"] += 1
                if not evaluation.feasible:
                    continue

                target_token = _location_token(removed, int(machine), int(position))
                target_tabu_key = (key, target_token)
                reverse_tabu_key = (key, old_token)
                candidate = _Candidate(
                    state=child,
                    evaluation=evaluation,
                    objective=float(evaluation.objective),
                    target_tabu_key=target_tabu_key,
                    reverse_tabu_key=reverse_tabu_key,
                    order=order,
                )
                order += 1
                all_feasible.append(candidate)
                stats["feasible_candidates"] += 1

                expiry = tabu_until.get(target_tabu_key, -1)
                is_tabu = expiry > iteration
                aspiration = candidate.objective < float(best_evaluation.objective) - EPSILON
                if is_tabu and not aspiration:
                    stats["tabu_rejections"] += 1
                    continue
                if is_tabu and aspiration:
                    stats["aspiration_overrides"] += 1
                admissible.append(candidate)
                stats["admissible_candidates"] += 1

            if stop_generation:
                break

        if not all_feasible:
            break
        if not admissible:
            # A short tenure or a small candidate sample can temporarily make
            # every candidate tabu. Selecting the best one preserves progress
            # instead of terminating the search prematurely.
            admissible = all_feasible
            stats["forced_tabu_moves"] += 1

        chosen = min(admissible, key=_candidate_sort_key)
        previous_objective = float(current_evaluation.objective)
        current_state = chosen.state
        current_evaluation = chosen.evaluation
        stats["iterations_completed"] += 1

        expiry = int(iteration) + int(tabu_tenure) + 1
        tabu_until[chosen.reverse_tabu_key] = expiry
        if current_evaluation.objective > previous_objective + EPSILON:
            stats["accepted_worse_moves"] += 1

        if current_evaluation.objective < best_evaluation.objective - EPSILON:
            best_state = current_state.clone()
            best_evaluation = current_evaluation
            stats["best_iteration"] = int(iteration) + 1

        stats["history"].append(
            {
                "iteration": int(iteration) + 1,
                "current_objective": float(current_evaluation.objective),
                "best_objective": float(best_evaluation.objective),
                "candidate_evaluations": int(evaluated_this_iteration),
                "feasible_candidates": len(all_feasible),
                "admissible_candidates": len(admissible),
            }
        )

    stats["best_objective"] = float(best_evaluation.objective)
    stats["tabu_entries"] = len(tabu_until)
    return best_state, best_evaluation, stats


if __name__ == "__main__":
    raise SystemExit("Import solve() from the benchmark runner.")
