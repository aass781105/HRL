"""TD-aware copy of the official ``insertion`` method.

The original method is not modified.  This variant keeps its multistart
construction and local relocation, but unions the original time-based
shortlist with candidates ranked by exact total-TD change.
"""

from __future__ import annotations

import random
import sys


_main = sys.modules.get("__main__")
if _main is not None and hasattr(_main, "fast_evaluate"):
    o = _main
else:
    import optimize_insertion as o


def _multistart(initial, seed):
    default = sorted(initial.new_job_ids, key=lambda j: o.b._job_priority(initial, j))
    shuffled = list(default)
    random.Random(seed).shuffle(shuffled)
    candidates = [o.search(initial, incremental=True)]
    for order in dict.fromkeys([tuple(default), tuple(reversed(default)), tuple(shuffled)]):
        candidates.append(
            o.search(
                initial,
                job_order=list(order),
                lookahead=True,
                incremental=True,
            )
        )
    return min(candidates, key=lambda item: item[1].objective)


def _td_positions(removed, key, current, limit=12):
    """Return positions with the smallest exact total-TD delta."""
    ranked = []
    for machine, position in o.b._candidate_positions(removed, key, 0):
        child = removed.clone()
        child.insert_new_op(key, machine, position)
        candidate = o.fast_evaluate(child)
        if not candidate.feasible:
            continue
        delta_td = candidate.td_total - current.td_total
        ranked.append(
            (
                delta_td,
                candidate.objective,
                candidate.mk,
                int(machine),
                int(position),
            )
        )
    ranked.sort()
    return [(machine, position) for _, _, _, machine, position in ranked[:limit]]


def _relocate_tdaware(solution, seed, sweeps=2):
    state, evaluation = solution
    rng = random.Random(seed)
    for _ in range(sweeps):
        improved = False
        keys = sorted(state.new_keys)
        rng.shuffle(keys)
        for key in keys:
            removed = state.clone()
            old_machine = removed.machine_by_key.pop(key)
            removed.machine_sequences[old_machine].remove(key)
            removed.active_keys.remove(key)
            partial = o.fast_evaluate(removed)
            assert partial.feasible

            # Keep the original time/delay shortlist and add TD-ranked slots.
            time_positions = o.shortlist(removed, key, partial, 12)
            td_positions = _td_positions(removed, key, evaluation, 12)
            positions = sorted(set(time_positions).union(td_positions))

            best = state, evaluation
            for machine, position in positions:
                child = removed.clone()
                child.insert_new_op(key, machine, position)
                candidate = o.fast_evaluate(child)
                if candidate.feasible and candidate.objective < best[1].objective - 1e-8:
                    best = child, candidate
            if best[1].objective < evaluation.objective - 1e-8:
                improved = True
                state, evaluation = best
        if not improved:
            break
    return state, evaluation


def solve_variant(initial, method, seed):
    if method != "inc_multistart_tdaware_local":
        raise ValueError(method)
    return _relocate_tdaware(_multistart(initial, seed), seed)
