"""Fixed-backbone insertion methods and their shared greedy helpers."""
import random
import sys

# Reuse the runner's module when invoked as a script rather than import twice.
o = sys.modules.get('__main__')
if not hasattr(o, 'fast_evaluate'):
    import optimize_insertion as o

LAST_TRACE = []


def random_shortlist(state, key, current, limit, rng):
    """Sample legal positions uniformly, without proxy-score ranking.

    This is an analysis control for the time/delay-ranked shortlist. Machine
    coverage is intentionally not forced; every sampled position is still
    structurally legal and is later checked by the exact evaluator.
    """
    positions = o.b._candidate_positions(state, key, 0)
    if not limit or len(positions) <= int(limit):
        return positions
    return sorted(rng.sample(positions, k=int(limit)))


def _relocate(solution, seed, sweeps=2, position_selector=None):
    state, evaluation = solution
    rng = random.Random(seed)
    for _ in range(sweeps):
        improved = False
        keys = sorted(state.new_keys)
        rng.shuffle(keys)
        for key in keys:
            removed = state.clone()
            m = removed.machine_by_key.pop(key)
            removed.machine_sequences[m].remove(key)
            removed.active_keys.remove(key)
            partial = o.fast_evaluate(removed)
            assert partial.feasible
            best = state, evaluation
            if position_selector is None:
                positions = o.shortlist(removed, key, partial, 12)
            else:
                positions = position_selector(removed, key, partial, 12)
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


def relocate(solution, seed, sweeps=2):
    return _relocate(solution, seed, sweeps)


def relocate_random_shortlist(solution, seed, sweeps=2):
    """Relocate with a seeded uniform shortlist instead of the time proxy."""
    position_rng = random.Random(int(seed) + 1_000_003)

    def select(state, key, current, limit):
        return random_shortlist(state, key, current, limit, position_rng)

    return _relocate(solution, seed, sweeps, position_selector=select)


def incremental_multistart(initial, seed):
    default = sorted(initial.new_job_ids, key=lambda j: o.b._job_priority(initial, j))
    shuffled = list(default)
    random.Random(seed).shuffle(shuffled)
    candidates = [o.search(initial, incremental=True)]
    for order in dict.fromkeys([tuple(default), tuple(reversed(default)), tuple(shuffled)]):
        candidates.append(o.search(initial, job_order=list(order), lookahead=True, incremental=True))
    return min(candidates, key=lambda item: item[1].objective)


def due_date_only(initial):
    """Construct once using due-date order only.

    Job id is only a deterministic tie-breaker when due dates are equal.
    """
    order = sorted(
        initial.new_job_ids,
        key=lambda jid: (
            float(initial.ops[initial.job_sequences[jid][0]].due),
            int(jid),
        ),
    )
    return o.search(initial, job_order=order, lookahead=True, incremental=True)


def random_order_only(initial, seed):
    """Construct once using one seeded random permutation of job ids."""
    order = sorted(initial.new_job_ids)
    random.Random(int(seed)).shuffle(order)
    return o.search(initial, job_order=order, lookahead=True, incremental=True)


def frontier(initial, width=2):
    from incremental_evaluation import prepare
    beams = [(initial, o.fast_evaluate(initial))]
    for _ in range(len(initial.new_keys)):
        expanded = []
        for state, evaluation in beams:
            for jid in state.new_job_ids:
                key = next((k for k in state.job_sequences[jid] if k not in state.active_keys), None)
                if key is None:
                    continue
                evaluate_slot = prepare(state, evaluation, key, o.b.Evaluation)
                for machine, position in o.b._candidate_positions(state, key, 0):
                    result = evaluate_slot(machine, position)
                    if result.feasible:
                        child = state.clone()
                        child.insert_new_op(key, machine, position)
                        expanded.append((child, result))
        expanded.sort(key=lambda item: o.score(*item, True))
        beams, seen = [], set()
        for item in expanded:
            signature = o.signature(item[0])
            if signature not in seen:
                seen.add(signature)
                beams.append(item)
                if len(beams) == width:
                    break
        if not beams:
            raise RuntimeError('Frontier search exhausted')
    return min(beams, key=lambda item: item[1].objective)


def solve_variant(initial, method, seed):
    LAST_TRACE.clear()
    if method == 'inc_all':
        return o.search(initial, incremental=True)
    if method == 'inc_dual_local':
        candidates = [o.search(initial, incremental=True),
                      o.search(initial, lookahead=True, incremental=True)]
        return relocate(min(candidates, key=lambda item: item[1].objective), seed)
    if method == 'greedy_insertion_no_relocate':
        return incremental_multistart(initial, seed)
    if method == 'greedy_insertion_due_only':
        return due_date_only(initial)
    if method == 'greedy_insertion_random_only':
        return random_order_only(initial, seed)
    if method in {'insertion', 'greedy_insertion'}:
        return due_date_only(initial)
    if method == 'greedy_insertion_random_shortlist':
        return relocate_random_shortlist(incremental_multistart(initial, seed), seed)
    if method in {'tabu_insertion', 'tabu_insertion_random_shortlist'}:
        from insertion_search_tabu import solve
        return solve(initial, seed, position_selection='random')[:2]
    if method == 'frontier2':
        return frontier(initial)
    raise ValueError(method)
