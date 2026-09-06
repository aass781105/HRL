"""Search diversification and new-operation-only local improvement."""
import math
import random
import sys

# Reuse the runner's module when invoked as a script rather than import twice.
o = sys.modules.get('__main__')
if not hasattr(o, 'fast_evaluate'):
    import optimize_insertion as o

LAST_TRACE = []

def portfolio(initial, seed):
    candidates = [o.search(initial, limit=12), o.multi_start(initial, seed),
                  o.search(initial, width=3, limit=12, lookahead=True)]
    return min(candidates, key=lambda item: item[1].objective)


def relocate(solution, seed, sweeps=2):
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
            for machine, position in o.shortlist(removed, key, partial, 12):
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


def escape_search(solution, seed, rounds=6):
    rng = random.Random(seed)
    current = best = solution
    for iteration in range(rounds):
        jobs = rng.sample(current[0].new_job_ids, min(1 + iteration % 2, len(current[0].new_job_ids)))
        partial = current[0].remove_new_jobs(jobs)
        candidate = o.search(partial, limit=12, lookahead=bool(iteration % 2), job_order=jobs)
        delta = candidate[1].objective - current[1].objective
        temperature = max(1.0, 0.02 * best[1].objective * (1 - iteration / rounds))
        accepted = delta <= 0 or rng.random() < math.exp(-delta / temperature)
        if accepted:
            current = candidate
        if candidate[1].objective < best[1].objective:
            best = candidate
        LAST_TRACE.append(dict(iteration=iteration, candidate_objective=candidate[1].objective,
                               current_objective=current[1].objective, best_objective=best[1].objective,
                               accepted=accepted, uphill=delta > 0, temperature=temperature))
    return best


def incremental_multistart(initial, seed):
    default = sorted(initial.new_job_ids, key=lambda j: o.b._job_priority(initial, j))
    shuffled = list(default)
    random.Random(seed).shuffle(shuffled)
    candidates = [o.search(initial, incremental=True)]
    for order in dict.fromkeys([tuple(default), tuple(reversed(default)), tuple(shuffled)]):
        candidates.append(o.search(initial, job_order=list(order), lookahead=True, incremental=True))
    return min(candidates, key=lambda item: item[1].objective)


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
    if method == 'inc_beam3':
        return o.search(initial, width=3, incremental=True)
    if method == 'inc_beam3_look':
        return o.search(initial, width=3, lookahead=True, incremental=True)
    if method == 'inc_dual_local':
        candidates = [o.search(initial, incremental=True),
                      o.search(initial, lookahead=True, incremental=True)]
        return relocate(min(candidates, key=lambda item: item[1].objective), seed)
    if method == 'inc_multistart_local':
        return relocate(incremental_multistart(initial, seed), seed)
    if method == 'frontier2':
        return frontier(initial)
    if method == 'beam3_all':
        return o.search(initial, width=3)
    if method == 'beam3_all_look':
        return o.search(initial, width=3, lookahead=True)
    if method == 'portfolio':
        return portfolio(initial, seed)
    if method == 'portfolio_local':
        return relocate(portfolio(initial, seed), seed)
    if method == 'portfolio_escape':
        return escape_search(portfolio(initial, seed), seed)
    if method == 'screen_local':
        return relocate(o.search(initial, limit=12, lookahead=True), seed)
    if method == 'beam_local':
        return relocate(o.search(initial, width=3, limit=12, lookahead=True), seed)
    raise ValueError(method)
