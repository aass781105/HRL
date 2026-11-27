"""Standalone greedy insertion for dynamic job-shop schedules.

The module deliberately has no dependency on the benchmark package.  Jobs and
operations are duck-typed so callers can use their own specification classes.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field, replace
from math import inf, isfinite
from time import perf_counter
from typing import Any


EPS = 1e-9
# MK+TD is twice the previous score; preserve its improvement threshold.
OBJECTIVE_EPS = 2 * EPS


@dataclass
class _Op:
    key: tuple[int, int]
    job_id: int
    op_idx: int
    spec: Any
    due: float
    arrival: float
    old: bool
    machine: int | None = None
    original_start: float = 0.0
    original_end: float = 0.0
    template: dict[str, Any] = field(default_factory=dict)


def _meta(job: Any) -> dict[str, Any]:
    value = getattr(job, "meta", {})
    return value if hasattr(value, "get") else {}


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _job_value(job: Any, names: tuple[str, ...], default: float) -> float:
    meta = _meta(job)
    for name in names:
        if name in meta:
            return _number(meta[name], default)
        if hasattr(job, name):
            return _number(getattr(job, name), default)
    return default


def _duration(spec: Any, machine: int) -> float:
    value = spec.proc_time_on(machine)
    value = _number(value, -1.0)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"operation is not eligible on machine {machine}")
    return value


def _operations(job: Any) -> list[Any]:
    return list(getattr(job, "operations"))


def _eligible(spec: Any, n_machines: int) -> list[int]:
    result = []
    for machine in range(n_machines):
        try:
            if _duration(spec, machine) > 0:
                result.append(machine)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    return result


def _duration_table(spec: Any, n_machines: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Cache machine eligibility and processing times for one operation."""
    durations = [0.0] * n_machines
    eligible = []
    for machine in range(n_machines):
        try:
            duration = _duration(spec, machine)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        durations[machine] = duration
        eligible.append(machine)
    return tuple(eligible), tuple(durations)


def _row_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["job"]), int(row["op"])


def _evaluate(ops: dict[tuple[int, int], _Op], jobs: dict[int, list[tuple[int, int]]],
              queues: list[list[tuple[int, int]]], active: set[tuple[int, int]],
              locked: set[tuple[int, int]], t_now: float,
              n_machines: int, *,
              job_prev: dict[tuple[int, int], tuple[int, int] | None],
              job_next: dict[tuple[int, int], tuple[int, int] | None],
              duration_by_key: dict[tuple[int, int], tuple[float, ...]]) -> tuple[dict[str, Any] | None, str]:
    nodes = [key for queue in queues for key in queue if key in active]
    queued = set(nodes)
    nodes += [key for key in active if key not in queued]
    node_set = set(nodes)
    machine_prev: dict[tuple[int, int], tuple[int, int]] = {}
    machine_next: dict[tuple[int, int], tuple[int, int]] = {}
    indegree = {key: 0 for key in nodes}

    for queue in queues:
        for left, right in zip(queue, queue[1:]):
            if left in node_set and right in node_set:
                machine_prev[right] = left
                machine_next[left] = right
            else:
                # An inactive operation breaks the machine edge, matching the
                # old add_edge() behavior for partially inserted jobs.
                machine_prev.pop(right, None)
                machine_next.pop(left, None)

    for key in nodes:
        previous = job_prev.get(key)
        if previous in node_set:
            indegree[key] += 1
        previous = machine_prev.get(key)
        if previous in node_set:
            indegree[key] += 1

    ready = [key for key in nodes if indegree[key] == 0]
    start: dict[tuple[int, int], float] = {}
    end: dict[tuple[int, int], float] = {}
    machine: dict[tuple[int, int], int] = {}
    while ready:
        key = ready.pop()
        op = ops[key]
        if op.machine is None or op.machine < 0 or op.machine >= n_machines:
            return None, "operation has no valid machine"
        duration = duration_by_key[key][op.machine]
        if duration <= 0 or not isfinite(duration):
            return None, "operation is not eligible on its machine"
        incoming = []
        previous = job_prev.get(key)
        if previous in node_set:
            incoming.append(previous)
        previous = machine_prev.get(key)
        if previous in node_set:
            incoming.append(previous)
        if key in locked:
            if op.machine != int(op.template["machine"]):
                return None, "locked operation changed machine"
            predecessor_ready = max([op.arrival] + [end[p] for p in incoming])
            if predecessor_ready > op.original_start + 1e-7:
                return None, "locked operation was delayed"
            begin = op.original_start
            finish = op.original_end
        else:
            lower = max([t_now, op.arrival] + [end[p] for p in incoming])
            begin = lower
            finish = begin + duration
        start[key], end[key], machine[key] = begin, finish, op.machine
        for successor in (job_next.get(key), machine_next.get(key)):
            if successor in indegree:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.append(successor)

    if len(end) != len(nodes):
        return None, "cycle in job/machine precedence graph"
    completion = {}
    old_td = new_td = 0.0
    for jid, sequence in jobs.items():
        present = [key for key in sequence if key in active]
        if not present:
            continue
        last = present[-1]
        completion[jid] = end[last]
        tardiness = max(0.0, end[last] - ops[last].due)
        if ops[last].old:
            old_td += tardiness
        else:
            new_td += tardiness
    mk = max(end.values(), default=0.0)
    td = old_td + new_td
    return {"start": start, "end": end, "machine": machine,
            "completion": completion, "mk": mk, "td": td,
            "objective": mk + td}, ""


def _score(evaluation: dict[str, Any], ops: dict[tuple[int, int], _Op],
           jobs: dict[int, list[tuple[int, int]]], new_ids: list[int],
           active: set[tuple[int, int]], t_now: float,
           min_duration_by_key: dict[tuple[int, int], float], *,
           score_mode: str = "objective",
           duration_by_key: dict[tuple[int, int], tuple[float, ...]] | None = None,
           ) -> tuple[float, float, float]:
    if score_mode == "td":
        value = evaluation["td"]
    else:
        value = evaluation["objective"]
    for jid in new_ids:
        sequence = jobs[jid]
        pending = [key for key in sequence if key not in active]
        if not pending:
            continue
        remaining = sum(min_duration_by_key[key] for key in pending)
        completion = evaluation["completion"].get(jid, t_now)
        due = ops[sequence[0]].due
        projected_completion = completion + remaining
        if score_mode == "lookahead" and duration_by_key is not None:
            next_key = pending[0]
            machine_tails = {
                machine: max(
                    (evaluation["end"][candidate]
                     for candidate, candidate_machine in evaluation["machine"].items()
                     if candidate_machine == machine),
                    default=t_now,
                )
                for machine in range(len(duration_by_key[next_key]))
            }
            next_completion = inf
            for machine, duration in enumerate(duration_by_key[next_key]):
                if duration > 0 and isfinite(duration):
                    next_completion = min(
                        next_completion,
                        max(completion, machine_tails[machine],
                            t_now, ops[next_key].arrival) + duration,
                    )
            if isfinite(next_completion):
                projected_completion = next_completion + sum(
                    min_duration_by_key[key] for key in pending[1:]
                )
        current_tardiness = (
            max(0.0, completion - due)
            if jid in evaluation["completion"] else 0.0
        )
        projected_tardiness = max(0.0, projected_completion - due)
        projected_delta = projected_tardiness - current_tardiness
        value += (2.0 if score_mode == "lookahead" else 1.0) * projected_delta
    return value, evaluation["mk"], evaluation["td"]


def _prepare_incremental_evaluator(
    ops: dict[tuple[int, int], _Op],
    jobs: dict[int, list[tuple[int, int]]],
    queues: list[list[tuple[int, int]]],
    active: set[tuple[int, int]],
    locked: set[tuple[int, int]],
    t_now: float,
    key: tuple[int, int],
    current: dict[str, Any],
    job_prev: dict[tuple[int, int], tuple[int, int] | None],
    duration_by_key: dict[tuple[int, int], tuple[float, ...]],
    job_successors: dict[tuple[int, int], tuple[tuple[int, int], ...]] | None = None,
):
    """Prepare exact delay propagation for all slots of one new operation.

    The baseline is already left-compacted by _evaluate(). Adding a new OP
    only adds precedence constraints, so a candidate can only delay this
    baseline, even when old future OPs may advance relative to the input plan.
    """
    active_nodes = set(active)
    successors: dict[tuple[int, int], set[tuple[int, int]]] = {
        active_key: set() for active_key in active_nodes
    }
    if job_successors is None:
        for sequence in jobs.values():
            for left, right in zip(sequence, sequence[1:]):
                if left in active_nodes and right in active_nodes:
                    successors[left].add(right)
    else:
        for left in active_nodes:
            successors[left].update(
                right for right in job_successors.get(left, ())
                if right in active_nodes
            )
    for queue in queues:
        for left, right in zip(queue, queue[1:]):
            if left in active_nodes and right in active_nodes:
                successors[left].add(right)

    reverse_successors: dict[tuple[int, int], set[tuple[int, int]]] = {
        active_key: set() for active_key in active_nodes
    }
    for left, right_set in successors.items():
        for right in right_set:
            reverse_successors[right].add(left)

    ranks = {
        active_key: index
        for index, active_key in enumerate(
            sorted(active_nodes, key=lambda item: (current["start"][item], item))
        )
    }
    last_by_job = {
        jid: next(
            (candidate for candidate in reversed(sequence) if candidate in active_nodes),
            None,
        )
        for jid, sequence in jobs.items()
    }
    previous_key = job_prev.get(key)
    cycle_ancestors: set[tuple[int, int]] = set()
    if previous_key is not None:
        pending_ancestors = [previous_key]
        while pending_ancestors:
            candidate = pending_ancestors.pop()
            if candidate in cycle_ancestors:
                continue
            cycle_ancestors.add(candidate)
            pending_ancestors.extend(reverse_successors.get(candidate, ()))

    def evaluate(machine: int, position: int):
        if machine < 0 or machine >= len(queues):
            return None, "invalid machine"
        duration = duration_by_key[key][machine]
        if duration <= 0 or not isfinite(duration):
            return None, "operation is not eligible on its machine"

        op = ops[key]
        queue = queues[machine]
        before = queue[position - 1] if position else None
        after = queue[position] if position < len(queue) else None
        previous = previous_key
        if after in cycle_ancestors:
            return None, "insertion cycle"
        start = max(
            t_now,
            op.arrival,
            current["end"].get(previous, 0.0),
            current["end"].get(before, 0.0),
        )
        end = start + duration
        changed_start = {key: start}
        changed_end = {key: end}
        pending: dict[tuple[int, int], float] = {}
        heap: list[tuple[int, tuple[int, int]]] = []

        def push(candidate: tuple[int, int], lower: float) -> None:
            if lower <= current["start"][candidate] + EPS:
                return
            if candidate not in pending:
                heapq.heappush(heap, (ranks[candidate], candidate))
            pending[candidate] = max(
                pending.get(candidate, current["start"][candidate]), lower
            )

        if after is not None:
            push(after, end)
        while heap:
            _, candidate = heapq.heappop(heap)
            new_start = pending[candidate]
            if candidate == previous:
                return None, "insertion cycle"
            if candidate in locked:
                return None, "locked operation delayed"
            candidate_machine = current["machine"].get(candidate)
            if candidate_machine is None:
                return None, "operation has no valid machine"
            candidate_duration = duration_by_key[candidate][candidate_machine]
            if candidate_duration <= 0 or not isfinite(candidate_duration):
                return None, "operation is not eligible on its machine"
            new_end = new_start + candidate_duration
            changed_start[candidate] = new_start
            changed_end[candidate] = new_end
            for successor in successors[candidate]:
                push(successor, new_end)

        starts = dict(current["start"])
        ends = dict(current["end"])
        starts.update(changed_start)
        ends.update(changed_end)
        machines = dict(current["machine"])
        machines[key] = machine
        completion = dict(current["completion"])
        completion[key[0]] = end
        for changed_key, changed_finish in changed_end.items():
            if last_by_job.get(changed_key[0]) == changed_key:
                completion[changed_key[0]] = changed_finish

        old_td = new_td = 0.0
        for jid, sequence in jobs.items():
            last = last_by_job.get(jid)
            if last is None:
                continue
            completion_time = completion[jid]
            tardiness = max(0.0, completion_time - ops[last].due)
            if ops[last].old:
                old_td += tardiness
            else:
                new_td += tardiness
        td = old_td + new_td
        mk = max(float(current["mk"]), max(changed_end.values(), default=0.0))
        return {
            "start": starts,
            "end": ends,
            "machine": machines,
            "completion": completion,
            "mk": mk,
            "td": td,
            "objective": mk + td,
        }, ""

    return evaluate


def _relocation_moves(ops, queues, active, locked, job_prev, job_next,
                      eligible_by_key, limit, rng):
    """Sample distinct non-noop moves of unlocked new operations."""
    if limit <= 0:
        return []
    moves = []
    for key in sorted(active):
        op = ops.get(key)
        if op is None or op.old or key in locked or op.machine is None:
            continue
        source_machine = int(op.machine)
        if key not in queues[source_machine]:
            continue
        source_position = queues[source_machine].index(key)
        base_queues = [list(queue) for queue in queues]
        base_queues[source_machine].pop(source_position)
        previous, following = job_prev.get(key), job_next.get(key)
        for machine in eligible_by_key.get(key, ()):
            machine = int(machine)
            sequence = base_queues[machine]
            lower = 0
            while lower < len(sequence) and sequence[lower] in locked:
                lower += 1
            if previous in sequence:
                lower = max(lower, sequence.index(previous) + 1)
            upper = sequence.index(following) if following in sequence else len(sequence)
            for position in range(lower, upper + 1):
                if machine == source_machine and position == source_position:
                    continue
                moves.append((key, machine, position))
    rng.shuffle(moves)
    return moves[:min(limit, len(moves))]


def _greedy_relocation_search(
    ops: dict[tuple[int, int], _Op],
    jobs: dict[int, list[tuple[int, int]]],
    queues: list[list[tuple[int, int]]],
    active: set[tuple[int, int]],
    locked: set[tuple[int, int]],
    t_now: float,
    n_machines: int,
    *,
    job_prev: dict[tuple[int, int], tuple[int, int] | None],
    job_next: dict[tuple[int, int], tuple[int, int] | None],
    duration_by_key: dict[tuple[int, int], tuple[float, ...]],
    eligible_by_key: dict[tuple[int, int], tuple[int, ...]],
    current: dict[str, Any],
    candidates: int,
    passes: int,
    seed: int,
    continue_on_stagnation: bool,
) -> tuple[dict[tuple[int, int], _Op], list[list[tuple[int, int]]], dict[str, Any]]:
    """Best-of-K OP relocation, accepting only strict MK/TD improvements.

    Only unlocked new operations move; old assignments and relative order
    remain fixed. Cross-machine moves require eligibility. The exact DAG
    evaluator rejects cycles and any delay to a locked operation.
    """
    target = max(0, int(candidates))
    pass_count = max(0, int(passes))
    if target == 0 or pass_count == 0:
        return ops, queues, current
    rng = random.Random(int(seed))
    current_ops = ops
    current_queues = queues
    current_evaluation = current

    for _ in range(pass_count):
        selected = _relocation_moves(
            current_ops, current_queues, active, locked, job_prev, job_next,
            eligible_by_key, target, rng,
        )
        if not selected:
            break

        best_ops = current_ops
        best_queues = current_queues
        best_evaluation = current_evaluation
        for key, machine, position in selected:
            candidate_ops = {
                key: replace(operation) for key, operation in current_ops.items()
            }
            candidate_queues = [list(queue) for queue in current_queues]
            source_machine = int(candidate_ops[key].machine)
            candidate_queues[source_machine].remove(key)
            candidate_queues[machine].insert(position, key)
            candidate_ops[key].machine = machine

            evaluation, _ = _evaluate(
                candidate_ops,
                jobs,
                candidate_queues,
                active,
                locked,
                t_now,
                n_machines,
                job_prev=job_prev,
                job_next=job_next,
                duration_by_key=duration_by_key,
            )
            if evaluation is not None and evaluation["objective"] < best_evaluation["objective"] - OBJECTIVE_EPS:
                best_ops = candidate_ops
                best_queues = candidate_queues
                best_evaluation = evaluation

        if best_evaluation["objective"] >= current_evaluation["objective"] - OBJECTIVE_EPS:
            if continue_on_stagnation:
                continue
            break
        current_ops = best_ops
        current_queues = best_queues
        current_evaluation = best_evaluation

    return current_ops, current_queues, current_evaluation


def _greedy_insert_core(old_rows, old_jobs, new_jobs, t_now, n_machines, *,
                        score_mode="objective", job_order="due",
                        relocation_candidates=0, relocation_passes=0, relocation_seed=0,
                        relocation_continue_on_stagnation=False, probe_first_operation=False,
                        reinsert_job_id=None):
    """Insert all ``new_jobs`` and return the complete schedule as row dicts.

    Existing rows are copied.  Rows with ``start < t_now`` are locked exactly;
    rows at or after the cut retain their machine assignments and relative
    order, but may start earlier than planned (never before t_now or arrival).
    A ``RuntimeError`` is raised when no feasible insertion exists.
    With ``probe_first_operation``, return only the selected OP1 start time.
    """
    n_machines = int(n_machines)
    t_now = float(t_now)
    if n_machines < 0 or not isfinite(t_now):
        raise ValueError("n_machines must be non-negative")
    rows = [dict(row) for row in old_rows]
    old_jobs = list(old_jobs)
    new_jobs = list(new_jobs)
    old_ids = [int(getattr(job, "job_id")) for job in old_jobs]
    new_ids_input = [int(getattr(job, "job_id")) for job in new_jobs]
    if len(set(old_ids)) != len(old_ids) or len(set(new_ids_input)) != len(new_ids_input):
        raise ValueError("duplicate job IDs")
    if set(old_ids) & set(new_ids_input):
        raise ValueError("old and new job IDs overlap")
    for row in rows:
        for name in ("job", "op", "machine", "start", "end"):
            if name not in row:
                raise ValueError(f"runtime row missing {name}")
        if not all(isfinite(_number(row[name], inf)) for name in ("start", "end")):
            raise ValueError("schedule times must be finite")
    row_keys = [_row_key(row) for row in rows]
    if len(set(row_keys)) != len(row_keys):
        raise ValueError("duplicate schedule rows")
    old_by_key = dict(zip(row_keys, rows))
    jobs = {int(getattr(job, "job_id")): job for job in old_jobs + new_jobs}
    ops: dict[tuple[int, int], _Op] = {}
    job_sequences: dict[int, list[tuple[int, int]]] = {}
    eligible_by_key: dict[tuple[int, int], tuple[int, ...]] = {}
    duration_by_key: dict[tuple[int, int], tuple[float, ...]] = {}
    min_duration_by_key: dict[tuple[int, int], float] = {}
    reinsert_keys = set()
    if reinsert_job_id is not None:
        reinsert_keys = {
            key for key, row in old_by_key.items()
            if key[0] == reinsert_job_id and float(row["start"]) >= t_now
        }
    old_keys = set(old_by_key)
    old_keys.difference_update(reinsert_keys)
    for job in jobs.values():
        jid = int(getattr(job, "job_id"))
        specs = _operations(job)
        offset = int(_meta(job).get("op_offset", 0) or 0)
        sequence = []
        for local_idx, spec in enumerate(specs):
            op_idx = local_idx + offset
            key = (jid, op_idx)
            eligible_machines, duration_table = _duration_table(spec, n_machines)
            eligible_by_key[key] = eligible_machines
            duration_by_key[key] = duration_table
            min_duration_by_key[key] = (
                min((duration_table[machine] for machine in eligible_machines), default=0.0)
            )
            row = old_by_key.get(key)
            is_old = key in old_keys
            due = _job_value(job, ("due_date", "due", "deadline"),
                             _number(row.get("due") if row else None, inf))
            arrival = max(_job_value(job, ("t_arrive", "arrival", "arrival_time", "release_time"), 0.0),
                          _number(_meta(job).get("ready_at"), 0.0))
            if not isfinite(arrival):
                raise ValueError("arrival time must be finite")
            if is_old:
                machine = int(row["machine"])
                begin = _number(row.get("start"), 0.0)
                finish = _number(row.get("end"), begin + _number(row.get("duration"), 0.0))
                if not isfinite(begin) or not isfinite(finish) or finish < begin:
                    raise ValueError("invalid old operation time")
                if machine < 0 or machine >= n_machines or duration_table[machine] <= 0:
                    raise ValueError(f"operation is not eligible on machine {machine}")
                if abs(finish - begin - duration_table[machine]) > 1e-7:
                    raise ValueError(f"old operation {(jid, op_idx)} duration mismatch")
                ops[key] = _Op(key, jid, int(key[1]), spec, due, arrival, True,
                                machine, begin, finish, row)
            else:
                ops[key] = _Op(key, jid, int(key[1]), spec, due,
                                max(t_now, arrival), False, template=row or {})
            sequence.append(key)
        job_sequences[jid] = sequence

    expected_old = set(key for jid in old_ids for key in job_sequences[jid])
    if expected_old != old_by_key.keys():
        missing = sorted(expected_old - old_by_key.keys())
        extra = sorted(old_by_key.keys() - expected_old)
        raise ValueError(f"old schedule/job mismatch: missing={missing}, extra={extra}")

    job_prev: dict[tuple[int, int], tuple[int, int] | None] = {}
    job_next: dict[tuple[int, int], tuple[int, int] | None] = {}
    for sequence in job_sequences.values():
        for position, key in enumerate(sequence):
            job_prev[key] = sequence[position - 1] if position else None
            job_next[key] = sequence[position + 1] if position + 1 < len(sequence) else None
    job_successors = {
        key: (job_next[key],) if job_next[key] is not None else ()
        for key in job_next
    }

    queues = [[] for _ in range(n_machines)]
    for row in sorted(rows, key=lambda item: (int(item["machine"]),
                                               float(item["start"]),
                                               float(item["end"]),
                                               int(item["job"]), int(item["op"]))):
        key = _row_key(row)
        if key in reinsert_keys:
            continue
        machine = int(row["machine"])
        if key not in ops:
            raise ValueError(f"row {key} is not represented by old_jobs")
        if machine < 0 or machine >= n_machines:
            raise ValueError(f"invalid old machine {machine}")
        queues[machine].append(key)
    locked = {key for key, op in ops.items() if op.old and op.original_start < t_now}
    active = set(old_keys)
    def new_job_key(jid):
        sequence = job_sequences[jid]
        if not sequence:
            return (inf, jid)
        first = sequence[0]
        due = ops[first].due
        workload = sum(min_duration_by_key[key] for key in sequence)
        if job_order == "risk":
            # Smaller projected slack is inserted first so urgent jobs do not
            # inherit delays from ordinary jobs in the same release batch.
            return (due - (t_now + workload), due, jid)
        if job_order == "reverse_due":
            return (-due, jid)
        return (due, jid)

    new_ids = sorted(
        new_ids_input + ([reinsert_job_id] if reinsert_keys else []),
        key=new_job_key,
    )
    base_evaluation, reason = _evaluate(
        ops,
        job_sequences,
        queues,
        active,
        locked,
        t_now,
        n_machines,
        job_prev=job_prev,
        job_next=job_next,
        duration_by_key=duration_by_key,
    )
    if base_evaluation is None:
        raise RuntimeError(reason)

    for jid in new_ids:
        for key in job_sequences[jid]:
            if key in active:
                continue
            candidates = []
            previous = job_prev[key]
            queue_positions = [
                {queue_key: position for position, queue_key in enumerate(queue)}
                for queue in queues
            ]
            evaluate_slot = _prepare_incremental_evaluator(
                ops,
                job_sequences,
                queues,
                active,
                locked,
                t_now,
                key,
                base_evaluation,
                job_prev,
                duration_by_key,
                job_successors,
            )
            for machine in eligible_by_key[key]:
                lower = 0
                while lower < len(queues[machine]) and queues[machine][lower] in locked:
                    lower += 1
                if previous is not None and ops.get(previous) and ops[previous].machine == machine:
                    previous_position = queue_positions[machine].get(previous)
                    if previous_position is not None:
                        lower = max(lower, previous_position + 1)
                for position in range(lower, len(queues[machine]) + 1):
                    evaluation, reason = evaluate_slot(machine, position)
                    if evaluation is not None:
                        candidate_active = active | {key}
                        candidates.append((
                            _score(
                                evaluation,
                                ops,
                                job_sequences,
                                new_ids,
                                candidate_active,
                                t_now,
                                min_duration_by_key,
                                score_mode=score_mode,
                                duration_by_key=duration_by_key,
                            ),
                            machine,
                            position,
                            reason,
                            evaluation,
                        ))
            if not candidates:
                raise RuntimeError(f"No feasible insertion for operation {key}")
            _, machine, position, _, base_evaluation = min(
                candidates,
                key=lambda candidate: (
                    candidate[0], candidate[1], candidate[2], candidate[3]
                ),
            )
            queues[machine].insert(position, key)
            ops[key].machine = machine
            active.add(key)
            if probe_first_operation:
                return float(base_evaluation["start"][key])

    evaluation, reason = _evaluate(
        ops,
        job_sequences,
        queues,
        active,
        locked,
        t_now,
        n_machines,
        job_prev=job_prev,
        job_next=job_next,
        duration_by_key=duration_by_key,
    )
    if evaluation is None:
        raise RuntimeError(reason)
    if int(relocation_candidates) > 0 and int(relocation_passes) > 0:
        ops, queues, evaluation = _greedy_relocation_search(
            ops,
            job_sequences,
            queues,
            active,
            locked,
            t_now,
            n_machines,
            job_prev=job_prev,
            job_next=job_next,
            duration_by_key=duration_by_key,
            eligible_by_key=eligible_by_key,
            current=evaluation,
            candidates=relocation_candidates,
            passes=relocation_passes,
            seed=relocation_seed,
            continue_on_stagnation=bool(relocation_continue_on_stagnation),
        )
    result = []
    for queue in queues:
        for key in queue:
            op = ops[key]
            row = dict(op.template)
            row.update(job=op.job_id, op=op.op_idx,
                       machine=evaluation["machine"][key],
                       start=evaluation["start"][key], end=evaluation["end"][key])
            row["duration"] = row["end"] - row["start"]
            if key in reinsert_keys:
                row["due"] = op.due
            if not op.old:
                row.setdefault("due", op.due)
                row.setdefault("phase", "new")
                row.setdefault("is_old", False)
            result.append(row)
    return result


def greedy_op1_start(old_rows, old_jobs, candidate, t_now, n_machines):
    """Probe OP1 using the normal scorer, including estimates for pending OPs.

    Keep the candidate's full operation sequence, but stop immediately after
    choosing OP1's machine/queue slot. No relocation or input mutation occurs.
    """
    if not _operations(candidate):
        raise ValueError("OP1 probe requires a candidate with at least one operation")
    return _greedy_insert_core(
        old_rows, old_jobs, [candidate], t_now, n_machines,
        probe_first_operation=True,
    )


def _schedule_metrics(rows, jobs):
    """Return final (TD, makespan) for comparing greedy candidates."""
    completion = {}
    for row in rows:
        jid = int(row["job"])
        completion[jid] = max(completion.get(jid, 0.0), float(row["end"]))
    td = 0.0
    for job in jobs:
        jid = int(getattr(job, "job_id"))
        if jid not in completion:
            continue
        due = _job_value(job, ("due_date", "due", "deadline"), inf)
        td += max(0.0, completion[jid] - due)
    mk = max((float(row["end"]) for row in rows), default=0.0)
    return td, mk


def greedy_repair_due_date_job(before, base, jobs, jid, t_now, n_machines, objective_weights):
    """Reinsert one changed job's unstarted suffix if the release OBJ improves."""
    from stability_metrics import compute_dynamic_stability_counts

    candidate = _greedy_insert_core(
        base, jobs, (), t_now, n_machines,
        reinsert_job_id=jid,
    )
    # Improvements caused only by retiming other jobs do not clear this job's tag.
    base_target = {_row_key(row): (row["machine"], row["start"], row["end"])
                   for row in base if int(row["job"]) == jid}
    if not any(base_target[_row_key(row)] != (row["machine"], row["start"], row["end"])
               for row in candidate if int(row["job"]) == jid):
        return base, False

    def score(rows):
        td, mk = _schedule_metrics(rows, jobs)
        counts = compute_dynamic_stability_counts(before, rows, t_now)
        costs = (mk, td, counts["abs_start_time_deviation"],
                 counts["pair_flip_count"], counts["machine_change_count"])
        return sum(weight * cost for weight, cost in zip(objective_weights, costs))

    if score(candidate) < score(base) - 1e-8:
        return candidate, True
    return base, False


def _repair_tardiest_job(
    rows,
    old_jobs,
    new_jobs,
    t_now,
    n_machines,
    *,
    deadline: float | None = None,
    max_candidates: int | None = None,
):
    """Try a small tardy-job repair beam under a caller-provided deadline.

    The initial greedy schedule remains the fallback.  Candidate jobs are
    ranked by their current tardiness, and each candidate is removed and
    reinserted with exact TD scoring until the deadline or candidate limit is
    reached.  This keeps the optional repair bounded instead of allowing an
    extra search phase to violate the dynamic scheduling time budget.
    """
    if not new_jobs:
        return rows
    if max_candidates is not None:
        max_candidates = max(1, int(max_candidates))
    current_metrics = _schedule_metrics(rows, list(old_jobs) + list(new_jobs))
    completion = {}
    rows_by_job = {}
    for row in rows:
        jid = int(row["job"])
        completion[jid] = max(completion.get(jid, 0.0), float(row["end"]))
        rows_by_job.setdefault(jid, []).append(row)
    candidates = []
    for job in new_jobs:
        jid = int(getattr(job, "job_id"))
        job_rows = rows_by_job.get(jid, [])
        if not job_rows or any(float(row["start"]) < float(t_now) for row in job_rows):
            continue
        due = _job_value(job, ("due", "due_date", "deadline"), inf)
        candidates.append((max(0.0, completion.get(jid, 0.0) - due), jid, job))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    if not candidates or candidates[0][0] <= 0.0:
        return rows

    best_rows = rows
    best_metrics = current_metrics
    candidate_jobs = (
        candidates
        if max_candidates is None
        else candidates[:max_candidates]
    )
    for _, target_id, target_job in candidate_jobs:
        if deadline is not None and perf_counter() >= deadline:
            break
        remaining_rows = [row for row in rows if int(row["job"]) != target_id]
        remaining_jobs = [
            job for job in list(old_jobs) + list(new_jobs)
            if int(getattr(job, "job_id")) != target_id
        ]
        try:
            repaired = _greedy_insert_core(
                remaining_rows,
                remaining_jobs,
                [target_job],
                t_now,
                n_machines,
                score_mode="td",
                job_order="risk",
            )
        except (RuntimeError, ValueError):
            continue
        repaired_metrics = _schedule_metrics(
            repaired, list(old_jobs) + list(new_jobs)
        )
        if repaired_metrics < best_metrics:
            best_rows = repaired
            best_metrics = repaired_metrics
            if best_metrics[0] <= 0.0:
                break
    return best_rows


def _repair_budget(value: Any, default: float | None = None) -> float | None:
    if value is None or str(value).strip().lower() in {"", "none", "off", "unlimited"}:
        return default
    budget = _number(value, inf)
    if not isfinite(budget) or budget < 0.0:
        raise ValueError("repair_time_budget_sec must be finite and non-negative")
    return budget


def greedy_insert(
    old_rows,
    old_jobs,
    new_jobs,
    t_now,
    n_machines,
    *,
    variant="baseline",
    repair_time_budget_sec=None,
    repair_max_candidates=None,
    repair_passes=2,
    swap_candidates=50,
    swap_passes=50,
    swap_seed=0,
    swap_continue_on_stagnation=True,
    relocation_candidates=None,
    relocation_passes=None,
    relocation_seed=None,
    relocation_continue_on_stagnation=None,
):
    """Insert jobs with a selectable search variant.

    This is the insertion-search primitive, not the dynamic buffer selector.
    Dynamic training/evaluation callers must pass the jobs selected by
    ``GlobalTimelineOrchestrator.greedy_buffer_candidates``.

    ``baseline`` preserves the original insertion-only greedy behavior.
    ``greedy_relocation`` adds best-of-K OP relocation with MK + TD.
    ``greedy_swap`` and ``swap_*`` remain legacy aliases for relocation; no
    pair-swap search is performed. Explicit relocation settings take priority.
    """
    variant = str(variant or "baseline").strip().lower()
    old_jobs = list(old_jobs)
    new_jobs = list(new_jobs)

    if variant == "baseline":
        return _greedy_insert_core(old_rows, old_jobs, new_jobs, t_now, n_machines)
    if variant in {"greedy_relocation", "greedy_swap"}:
        return _greedy_insert_core(
            old_rows,
            old_jobs,
            new_jobs,
            t_now,
            n_machines,
            relocation_candidates=swap_candidates if relocation_candidates is None else relocation_candidates,
            relocation_passes=swap_passes if relocation_passes is None else relocation_passes,
            relocation_seed=swap_seed if relocation_seed is None else relocation_seed,
            relocation_continue_on_stagnation=(swap_continue_on_stagnation
                if relocation_continue_on_stagnation is None else relocation_continue_on_stagnation),
        )
    if variant == "sequential":
        current_rows = [dict(row) for row in old_rows]
        committed_jobs = list(old_jobs)
        ordered_jobs = sorted(
            new_jobs,
            key=lambda job: (
                _job_value(job, ("due", "due_date", "deadline"), inf),
                int(getattr(job, "job_id")),
            ),
        )
        for job in ordered_jobs:
            current_rows = _greedy_insert_core(
                current_rows,
                committed_jobs,
                [job],
                t_now,
                n_machines,
            )
            committed_jobs.append(job)
        return current_rows
    if variant == "td_delta":
        return _greedy_insert_core(
            old_rows, old_jobs, new_jobs, t_now, n_machines, score_mode="td"
        )
    if variant == "lookahead":
        return _greedy_insert_core(
            old_rows,
            old_jobs,
            new_jobs,
            t_now,
            n_machines,
            score_mode="lookahead",
        )
    if variant == "risk_order":
        return _greedy_insert_core(
            old_rows,
            old_jobs,
            new_jobs,
            t_now,
            n_machines,
            job_order="risk",
        )
    if variant == "repair":
        started = perf_counter()
        initial = _greedy_insert_core(
            old_rows, old_jobs, new_jobs, t_now, n_machines
        )
        budget = _repair_budget(repair_time_budget_sec)
        deadline = started + budget if budget is not None else None
        repaired = initial
        repaired_metrics = _schedule_metrics(repaired, old_jobs + new_jobs)
        for _ in range(max(1, int(repair_passes))):
            improved = _repair_tardiest_job(
                repaired,
                old_jobs,
                new_jobs,
                t_now,
                n_machines,
                deadline=deadline,
                max_candidates=repair_max_candidates,
            )
            improved_metrics = _schedule_metrics(improved, old_jobs + new_jobs)
            if improved_metrics >= repaired_metrics:
                break
            repaired = improved
            repaired_metrics = improved_metrics
        return repaired
    if variant == "beam3":
        candidates = []
        for order in ("due", "risk", "reverse_due"):
            try:
                candidate = _greedy_insert_core(
                    old_rows,
                    old_jobs,
                    new_jobs,
                    t_now,
                    n_machines,
                    job_order=order,
                )
            except (RuntimeError, ValueError):
                continue
            candidates.append((
                _schedule_metrics(candidate, old_jobs + new_jobs),
                candidate,
            ))
        if not candidates:
            raise RuntimeError("No feasible beam candidate")
        return min(candidates, key=lambda item: item[0])[1]
    if variant == "adaptive":
        started = perf_counter()
        initial = _greedy_insert_core(
            old_rows,
            old_jobs,
            new_jobs,
            t_now,
            n_machines,
            score_mode="td",
            job_order="risk",
        )
        if len(new_jobs) >= 3:
            budget = _repair_budget(repair_time_budget_sec)
            repaired = initial
            repaired_metrics = _schedule_metrics(repaired, old_jobs + new_jobs)
            for _ in range(max(1, int(repair_passes))):
                improved = _repair_tardiest_job(
                    repaired,
                    old_jobs,
                    new_jobs,
                    t_now,
                    n_machines,
                    deadline=started + budget if budget is not None else None,
                    max_candidates=repair_max_candidates,
                )
                improved_metrics = _schedule_metrics(improved, old_jobs + new_jobs)
                if improved_metrics >= repaired_metrics:
                    break
                repaired = improved
                repaired_metrics = improved_metrics
            return repaired
        return initial
    raise ValueError(
        f"Unknown greedy variant {variant!r}; expected baseline, sequential, "
        "greedy_relocation (legacy: greedy_swap), td_delta, repair, beam3, lookahead, adaptive, or risk_order"
    )


__all__ = ["greedy_insert"]
