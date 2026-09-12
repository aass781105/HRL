"""Diversity-aware Beam-2 construction for fixed-backbone insertion."""

from __future__ import annotations

import math
import random
import sys

from insertion_search_variants import relocate


_main = sys.modules.get("__main__")
if _main is not None and hasattr(_main, "fast_evaluate"):
    o = _main
else:
    import optimize_insertion as o


def _placement_map(state):
    """Map each active new OP to its machine and immediate queue anchors."""
    placements = {}
    for key in sorted(state.new_keys):
        if key not in state.active_keys:
            continue
        machine = state.machine_by_key[key]
        queue = state.machine_sequences[machine]
        position = queue.index(key)
        previous = queue[position - 1] if position else None
        following = queue[position + 1] if position + 1 < len(queue) else None
        placements[key] = (int(machine), previous, following)
    return placements


def _placement_distance(left, right):
    """Count active new OPs with a different machine or queue neighborhood."""
    left_map = _placement_map(left)
    right_map = _placement_map(right)
    return sum(left_map.get(key) != right_map.get(key) for key in set(left_map).union(right_map))


def _minimum_distance(state):
    active_new_count = sum(key in state.active_keys for key in state.new_keys)
    return max(1, int(math.ceil(0.2 * active_new_count)))


def _select_diverse_beam(expanded, lookahead):
    """Keep the best state plus a structurally distinct second state."""
    ranked = sorted(expanded, key=lambda item: o.score(*item, lookahead))
    unique = []
    seen = set()
    for item in ranked:
        state_signature = o.signature(item[0])
        if state_signature in seen:
            continue
        seen.add(state_signature)
        unique.append(item)

    if len(unique) <= 2:
        return unique

    best = unique[0]
    minimum_distance = _minimum_distance(best[0])
    second = next(
        (item for item in unique[1:] if _placement_distance(best[0], item[0]) >= minimum_distance),
        unique[1],
    )
    return [best, second]


def _diverse_beam_search(initial, lookahead=False, job_order=None):
    """Construct one complete insertion using a diversity-aware Beam-2."""
    from incremental_evaluation import prepare

    beams = [(initial, o.fast_evaluate(initial))]
    order = job_order or sorted(initial.new_job_ids, key=lambda jid: o.b._job_priority(initial, jid))
    for job_id in order:
        for key in initial.job_sequences[job_id]:
            expanded = []
            for state, current in beams:
                evaluate_slot = prepare(state, current, key, o.b.Evaluation)
                for machine, position in o.shortlist(state, key, current, 0):
                    result = evaluate_slot(machine, position)
                    if not result.feasible:
                        continue
                    child = state.clone()
                    child.insert_new_op(key, machine, position)
                    expanded.append((child, result))
            if not expanded:
                raise RuntimeError("No feasible insertion")
            beams = _select_diverse_beam(expanded, lookahead)
    return min(beams, key=lambda item: item[1].objective)


def _diverse_beam_multistart(initial, seed):
    """Use the original three job orders, with Beam-2 on every construction."""
    default = sorted(initial.new_job_ids, key=lambda jid: o.b._job_priority(initial, jid))
    shuffled = list(default)
    random.Random(seed).shuffle(shuffled)
    candidates = [_diverse_beam_search(initial, lookahead=False)]
    for order in dict.fromkeys([tuple(default), tuple(reversed(default)), tuple(shuffled)]):
        candidates.append(_diverse_beam_search(initial, lookahead=True, job_order=list(order)))
    return min(candidates, key=lambda item: item[1].objective)


def solve_variant(initial, method, seed):
    if method != "inc_multistart_diverse_beam2_local":
        raise ValueError(method)
    return relocate(_diverse_beam_multistart(initial, seed), seed)
