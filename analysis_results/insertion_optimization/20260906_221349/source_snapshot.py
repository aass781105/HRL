"""Paired insertion experiments; never changes the historical benchmark module."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import run_urgent_insertion_benchmark as b

ORACLE = b._evaluate


def fast_evaluate(state, mw=0.5, tw=0.5):
    nodes = sorted(state.active_keys)
    index = {key: i for i, key in enumerate(nodes)}
    successors = [[] for _ in nodes]
    degree = [0] * len(nodes)
    ready_time = [0.0] * len(nodes)

    def edges(sequence):
        previous = None
        for key in sequence:
            if key not in index:
                continue
            current = index[key]
            if previous is not None:
                # Duplicate job/machine edges are harmless: count and remove both.
                successors[previous].append(current)
                degree[current] += 1
            previous = current

    for sequence in state.job_sequences.values():
        edges(sequence)
    for sequence in state.machine_sequences:
        edges(sequence)
    stack = [i for i, d in enumerate(degree) if d == 0]
    start, end, machine = {}, {}, {}
    for i in stack:
        key = nodes[i]
        op = state.ops[key]
        m = state.machine_by_key.get(key, -1)
        if m < 0 or m >= state.n_machines or op.pt_by_machine[m] <= 0:
            return b.Evaluation(False, reason="invalid machine")
        if op.is_old and key in state.locked_keys:
            if m != op.original_machine or ready_time[i] > op.original_start + 1e-7:
                return b.Evaluation(False, reason="locked operation changed")
            s, e = op.original_start, op.original_end
        else:
            s = max(state.t_cut, op.arrival_time, ready_time[i],
                    op.original_start if op.is_old else 0.0)
            e = s + float(op.pt_by_machine[m])
        start[key], end[key], machine[key] = s, e, m
        for nxt in successors[i]:
            ready_time[nxt] = max(ready_time[nxt], e)
            degree[nxt] -= 1
            if degree[nxt] == 0:
                stack.append(nxt)
    if len(end) != len(nodes):
        return b.Evaluation(False, reason="cycle")
    completion = {}
    old_td = new_td = 0.0
    for jid, sequence in state.job_sequences.items():
        last = next((key for key in reversed(sequence) if key in end), None)
        if last is None:
            continue
        completion[jid] = end[last]
        tardiness = max(0.0, end[last] - state.ops[last].due)
        if state.ops[last].is_old:
            old_td += tardiness
        else:
            new_td += tardiness
    mk = max(end.values(), default=0.0)
    return b.Evaluation(True, start, end, machine, completion, mk,
                        old_td, new_td, old_td + new_td,
                        mw * mk + tw * (old_td + new_td))


def signature(state):
    return tuple(tuple(sequence) for sequence in state.machine_sequences)


def insertion_clone(state):
    """Copy only fields changed by insertion; problem metadata is read-only."""
    return b.ScheduleState(state.ops, state.job_sequences,
        [list(seq) for seq in state.machine_sequences], dict(state.machine_by_key),
        set(state.active_keys), state.locked_keys, state.old_keys, state.new_keys,
        state.new_job_ids, state.locked_prefix_len, state.t_cut, state.n_machines)


def score(state, evaluation, lookahead):
    value = evaluation.objective
    if lookahead:
        for jid in state.new_job_ids:
            seq = state.job_sequences[jid]
            pending = [key for key in seq if key not in state.active_keys]
            if not pending:
                continue
            remaining = sum(float(min(state.ops[key].pt_by_machine[
                state.ops[key].pt_by_machine > 0])) for key in pending)
            ct = evaluation.completion.get(jid, state.t_cut)
            due = state.ops[seq[0]].due
            # Estimate the missing suffix rather than mistaking a prefix for a job.
            value += 0.5 * (max(0.0, ct + remaining - due) -
                            (max(0.0, ct - due) if jid in evaluation.completion else 0.0))
    return value, evaluation.mk, evaluation.td_total


def shortlist(state, key, current, limit):
    positions = b._candidate_positions(state, key, 0)
    if not limit or len(positions) <= limit:
        return positions
    seq = state.job_sequences[key[0]]
    ix = seq.index(key)
    ready = max(state.t_cut, current.end.get(seq[ix - 1], state.t_cut) if ix else state.t_cut)
    ranked = []
    for m, pos in positions:
        queue = state.machine_sequences[m]
        prev_end = current.end[queue[pos - 1]] if pos else 0.0
        finish = max(ready, prev_end) + float(state.ops[key].pt_by_machine[m])
        delay = max(0.0, finish - current.start[queue[pos]]) if pos < len(queue) else 0.0
        ranked.append((finish + 2.0 * delay, m, pos))
    ranked.sort()
    selected = {(m, pos) for _, m, pos in ranked[:limit]}
    # Preserve machine diversity even if one machine dominates the proxy score.
    for m in sorted({m for m, _ in positions}):
        best = next(row for row in ranked if row[1] == m)
        selected.add((m, best[2]))
    return sorted(selected)


def search(initial, width=1, limit=0, lookahead=False, job_order=None, incremental=False):
    beams = [(initial, fast_evaluate(initial))]
    order = job_order or sorted(initial.new_job_ids, key=lambda j: b._job_priority(initial, j))
    for jid in order:
        for key in initial.job_sequences[jid]:
            expanded = []
            for state, current in beams:
                options = shortlist(state, key, current, limit)
                if incremental:
                    from incremental_evaluation import prepare
                    evaluate_slot = prepare(state, current, key, b.Evaluation)
                for m, pos in options:
                    if incremental:
                        result = evaluate_slot(m, pos)
                        if not result.feasible:
                            continue
                    child = insertion_clone(state)
                    child.insert_new_op(key, m, pos)
                    if not incremental:
                        result = fast_evaluate(child)
                    if result.feasible:
                        expanded.append((child, result))
                if not expanded and limit:
                    for m, pos in b._candidate_positions(state, key, 0):
                        child = state.clone()
                        child.insert_new_op(key, m, pos)
                        result = fast_evaluate(child)
                        if result.feasible:
                            expanded.append((child, result))
            expanded.sort(key=lambda item: score(*item, lookahead))
            beams, seen = [], set()
            for item in expanded:
                sig = signature(item[0])
                if sig not in seen:
                    seen.add(sig)
                    beams.append(item)
                    if len(beams) == width:
                        break
            if not beams:
                raise RuntimeError("No feasible insertion")
    return min(beams, key=lambda item: item[1].objective)


def multi_start(initial, seed):
    rng = random.Random(seed)
    default = sorted(initial.new_job_ids, key=lambda j: b._job_priority(initial, j))
    orders = [default, list(reversed(default))]
    shuffled = list(default)
    rng.shuffle(shuffled)
    orders.append(shuffled)
    unique = dict.fromkeys(tuple(order) for order in orders)
    return min((search(initial, limit=12, lookahead=True, job_order=list(order))
                for order in unique), key=lambda item: item[1].objective)


def audit(initial, state, result):
    expected = ORACLE(state, 0.5, 0.5)
    assert result.feasible and expected.feasible
    assert abs(result.objective - expected.objective) < 1e-7
    assert all(abs(result.start[key] - expected.start[key]) < 1e-7 for key in state.active_keys)
    assert state.active_keys == state.old_keys | state.new_keys
    for m, seq in enumerate(state.machine_sequences):
        assert [key for key in seq if key in state.old_keys] == initial.machine_sequences[m]
    assert all(state.machine_by_key[key] == initial.machine_by_key[key] for key in state.old_keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(1, 11)))
    parser.add_argument('--new-jobs', nargs='+', type=int, default=[1, 3, 5])
    parser.add_argument('--methods', nargs='+', default=['legacy_all', 'fast_all', 'screen12',
                        'screen12_look', 'beam3_screen12', 'multistart'])
    args = parser.parse_args(b.ORIGINAL_ARGV[1:])
    out = b.ROOT / 'analysis_results/insertion_optimization' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(f'[OUTPUT] {out}', flush=True)
    (out / 'manifest.json').write_text(json.dumps(dict(args=vars(args),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256((b.ROOT / 'trained_weights/lower_level/referencePPO.pth').read_bytes()).hexdigest()), indent=2))
    shutil.copy2(__file__, out / 'source_snapshot.py')
    shutil.copy2(Path(__file__).with_name('insertion_search_variants.py'), out / 'variants_snapshot.py')
    shutil.copy2(Path(__file__).with_name('incremental_evaluation.py'), out / 'incremental_snapshot.py')
    ppo = b._load_policy(b.ROOT / 'trained_weights/lower_level/referencePPO.pth', stability_enabled=False)
    rows = []
    audit_count = 0
    for seed in args.seeds:
        base = b._initial_case(ppo, seed, 50, 0.5)
        for count in args.new_jobs:
            group = b._new_group(seed, 50, count)
            rng = b.np.random.default_rng(seed * 1_000_003 + 50 * 10_007 + count * 101)
            cut = float(rng.uniform(0.1, 0.8))
            case = replace(base, t_cut=base.initial_mk * cut)
            for due, lo, hi, offset in [('urgent', -1, 1, 17), ('normal', 1, 3, 31)]:
                rng = b.np.random.default_rng(seed * 2_000_003 + 50 * 20_011 + count * 211 + offset)
                k = float(rng.uniform(lo, hi))
                initial = b._make_state(case, group, k)
                case_dir = out / f'seed{seed}_new{count}_{due}'
                case_dir.mkdir()
                before = b._state_rows(initial, fast_evaluate(initial), 'before')
                b._write_csv(case_dir / 'before.csv', before, list(before[0]))
                # Differential checks include partial schedules and infeasible cycles.
                probe = initial
                for key in sorted(initial.new_keys)[:5]:
                    options = []
                    from incremental_evaluation import prepare
                    evaluate_slot = prepare(probe, fast_evaluate(probe), key, b.Evaluation)
                    for m, pos in b._candidate_positions(probe, key, 0):
                        child = probe.clone()
                        child.insert_new_op(key, m, pos)
                        actual, expected = fast_evaluate(child), ORACLE(child, 0.5, 0.5)
                        incremental_result = evaluate_slot(m, pos)
                        assert actual.feasible == expected.feasible
                        assert incremental_result.feasible == expected.feasible
                        if actual.feasible:
                            assert abs(actual.objective - expected.objective) < 1e-7
                            assert actual.start == expected.start
                            assert incremental_result.start == expected.start
                            assert abs(incremental_result.objective - expected.objective) < 1e-7
                            options.append((child, actual))
                        audit_count += 1
                    probe = min(options, key=lambda item: item[1].objective)[0]
                methods = list(args.methods)
                random.Random(seed * 101 + count + offset).shuffle(methods)
                for method in methods:
                    t = time.perf_counter()
                    if method == 'legacy_all':
                        state, result = b._build_sequential_jobs(initial, initial.new_job_ids, 1, 0, .5, .5)
                    elif method == 'fast_all':
                        state, result = search(initial)
                    elif method == 'screen12':
                        state, result = search(initial, limit=12)
                    elif method == 'screen12_look':
                        state, result = search(initial, limit=12, lookahead=True)
                    elif method == 'beam3_screen12':
                        state, result = search(initial, width=3, limit=12, lookahead=True)
                    elif method == 'multistart':
                        state, result = multi_start(initial, seed)
                    else:
                        from insertion_search_variants import solve_variant, LAST_TRACE
                        state, result = solve_variant(initial, method, seed)
                    seconds = time.perf_counter() - t
                    if method.startswith('portfolio_escape'):
                        (case_dir / f'{method}_trace.json').write_text(json.dumps(LAST_TRACE, indent=2))
                    audit(initial, state, result)
                    details = b._state_rows(state, result, method)
                    b._write_csv(case_dir / f'{method}.csv', details, list(details[0]))
                    row = dict(seed=seed, new_jobs=count, due=due, k=k, tcut_ratio=cut,
                               method=method, mk=result.mk, td=result.td_total,
                               old_td=result.td_old, new_td=result.td_new,
                               objective=result.objective, runtime_ms=seconds*1000,
                               flip=0, mchg=0)
                    rows.append(row)
                    b._write_csv(out / 'results.csv', rows, list(row))
                    print(f'[CASE] {seed}/{count}/{due} {method}: TD={result.td_total:.1f} time={seconds:.3f}s', flush=True)
    (out / 'audit.json').write_text(json.dumps({'candidate_checks': audit_count, 'final_checks': len(rows)}))
    print(f'[DONE] {out} audited={audit_count}', flush=True)


if __name__ == '__main__':
    main()
