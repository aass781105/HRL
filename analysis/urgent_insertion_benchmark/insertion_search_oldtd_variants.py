"""Old-job-TD-aware copy of the official ``insertion`` method.

The original method and its multi-start job order are unchanged. This copy
only expands restricted local relocation with positions ranked by the exact
change in old-job tardiness.
"""

from __future__ import annotations

import random
import sys

from insertion_search_variants import incremental_multistart


_main = sys.modules.get("__main__")
if _main is not None and hasattr(_main, "fast_evaluate"):
    o = _main
else:
    import optimize_insertion as o


def _time_proxy_positions(removed, key, current, limit=6):
    """Return at most ``limit`` positions ranked by the original time proxy."""
    positions = o.b._candidate_positions(removed, key, 0)
    if len(positions) <= limit:
        return positions

    sequence = removed.job_sequences[key[0]]
    op_index = sequence.index(key)
    predecessor_end = current.end.get(sequence[op_index - 1], removed.t_cut) if op_index else removed.t_cut
    ready = max(removed.t_cut, predecessor_end)
    ranked = []
    for machine, position in positions:
        queue = removed.machine_sequences[machine]
        previous_end = current.end[queue[position - 1]] if position else 0.0
        finish = max(ready, previous_end) + float(removed.ops[key].pt_by_machine[machine])
        delay = max(0.0, finish - current.start[queue[position]]) if position < len(queue) else 0.0
        ranked.append((finish + 2.0 * delay, int(machine), int(position)))
    ranked.sort()
    return [(machine, position) for _, machine, position in ranked[:limit]]


def _old_td_positions(removed, key, current, limit=6):
    """Return legal positions with the smallest exact old-TD increase."""
    ranked = []
    for machine, position in o.b._candidate_positions(removed, key, 0):
        child = removed.clone()
        child.insert_new_op(key, machine, position)
        candidate = o.fast_evaluate(child)
        if not candidate.feasible:
            continue
        delta_old_td = candidate.td_old - current.td_old
        ranked.append(
            (
                delta_old_td,
                candidate.objective,
                candidate.mk,
                int(machine),
                int(position),
            )
        )
    ranked.sort()
    return [(machine, position) for _, _, _, machine, position in ranked[:limit]]


def _relocate_oldtd(solution, seed, sweeps=2):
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

            # Use a strict 6 + 6 candidate budget; overlap reduces the total.
            time_positions = _time_proxy_positions(removed, key, partial, 6)
            old_td_positions = _old_td_positions(removed, key, evaluation, 6)
            positions = sorted(set(time_positions).union(old_td_positions))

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
    if method != "inc_multistart_oldtd_local":
        raise ValueError(method)
    return _relocate_oldtd(incremental_multistart(initial, seed), seed)
