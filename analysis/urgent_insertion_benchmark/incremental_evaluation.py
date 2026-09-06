"""Exact delay propagation for append-in-job, arbitrary machine-slot insertion.

Only supports a new operation whose job suffix is not scheduled. General
relocation still uses the full DAG oracle; removing an operation can advance
other operations and is not covered by this monotone propagation routine.
"""
import heapq


def prepare(state, current, key, evaluation_type):
    assert key not in state.active_keys and not state.ops[key].is_old
    job = state.job_sequences[key[0]]
    pos = job.index(key)
    assert not any(k in state.active_keys for k in job[pos:])
    previous = job[pos - 1] if pos else None
    assert previous is None or previous in state.active_keys
    successors = {k: set() for k in state.active_keys}
    for seq in list(state.job_sequences.values()) + state.machine_sequences:
        active = [k for k in seq if k in state.active_keys]
        for a, c in zip(active, active[1:]):
            successors[a].add(c)
    # Positive processing times make chronological start order topological.
    ranks = {k: i for i, k in enumerate(sorted(state.active_keys, key=lambda k: (current.start[k], k)))}
    last_by_job = {jid: next((k for k in reversed(seq) if k in state.active_keys), None)
                   for jid, seq in state.job_sequences.items()}
    job_data = [(jid, state.ops[seq[0]].due, state.ops[seq[0]].is_old)
                for jid, seq in state.job_sequences.items()]

    def evaluate(machine, position):
        op = state.ops[key]
        queue = state.machine_sequences[machine]
        before = queue[position - 1] if position else None
        after = queue[position] if position < len(queue) else None
        start = max(state.t_cut, op.arrival_time, current.end.get(previous, 0), current.end.get(before, 0))
        end = start + float(op.pt_by_machine[machine])
        changed_start, changed_end = {key: start}, {key: end}
        pending = {}
        heap = []

        def push(k, lower):
            if lower <= current.start[k] + 1e-12:
                return
            if k not in pending:
                heapq.heappush(heap, (ranks[k], k))
            pending[k] = max(pending.get(k, current.start[k]), lower)

        if after is not None:
            push(after, end)
        while heap:
            _, k = heapq.heappop(heap)
            new_start = pending[k]
            if k == previous:
                return evaluation_type(False, reason='insertion cycle')
            if k in state.locked_keys:
                return evaluation_type(False, reason='locked operation delayed')
            new_end = new_start + float(state.ops[k].pt_by_machine[state.machine_by_key[k]])
            changed_start[k], changed_end[k] = new_start, new_end
            for nxt in successors[k]:
                push(nxt, new_end)
        starts, ends = dict(current.start), dict(current.end)
        starts.update(changed_start)
        ends.update(changed_end)
        machines = dict(current.machine)
        machines[key] = machine
        completion = dict(current.completion)
        completion[key[0]] = end
        for k, ct in changed_end.items():
            if last_by_job.get(k[0]) == k:
                completion[k[0]] = ct
        # Preserve oracle summation order so floating-point ties stay identical.
        old_td = new_td = 0.0
        for jid, due, is_old in job_data:
            if jid not in completion:
                continue
            td = max(0.0, completion[jid] - due)
            if is_old:
                old_td += td
            else:
                new_td += td
        mk = max(current.mk, max(changed_end.values()))
        return evaluation_type(True, starts, ends, machines, completion, mk,
                               old_td, new_td, old_td + new_td, .5 * mk + .5 * (old_td + new_td))

    return evaluate
