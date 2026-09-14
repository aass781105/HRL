"""Benchmark urgent-job insertion while preserving an old schedule backbone.

The benchmark is intentionally independent from the dynamic HRL environment.
It generates one fixed old PPO schedule from time zero and compares insertion
heuristics against a full lower-level PPO reschedule of the same full problem.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import random
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_ARGV = list(sys.argv)
METHOD_ALIASES = {"insertion": "greedy_insertion"}
DEFAULT_METHODS = (
    "greedy_insertion",
    "tabu_insertion",
    "ga_insertion",
    "full_ppo_reference",
)
ANALYSIS_METHODS = (
    "greedy_insertion_no_relocate",
    "greedy_insertion_due_only",
    "greedy_insertion_random_only",
    "greedy_insertion_random_shortlist",
    "tabu_insertion_random_shortlist",
)
KNOWN_METHODS = DEFAULT_METHODS + ANALYSIS_METHODS


def _canonical_method(method: object) -> str:
    """Normalize the retired public method name in CLI and historical rows."""
    value = str(method)
    return METHOD_ALIASES.get(value, value)


def _default_config_path() -> Path:
    candidates = sorted(ROOT.rglob("train_ll_referencePPO.yml"))
    if candidates:
        return candidates[0]
    candidates = sorted(ROOT.rglob("*.yml"))
    if not candidates:
        raise FileNotFoundError("No YAML configuration file was found.")
    return candidates[0]


# params.py parses sys.argv at import time. Hide benchmark-only arguments from
# it, then parse them after the project modules are loaded.
_bootstrap = argparse.ArgumentParser(add_help=False)
_bootstrap.add_argument("--config", default=str(_default_config_path()))
_bootstrap_args, _ = _bootstrap.parse_known_args(ORIGINAL_ARGV[1:])
sys.argv = [ORIGINAL_ARGV[0], "--config", _bootstrap_args.config]

os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from params import configs


if not torch.cuda.is_available() and str(getattr(configs, "device", "cpu")).startswith("cuda"):
    configs.device = "cpu"

# This benchmark emulates the fixed-operation, no-stability-state reference
# lower PPO. These assignments must happen before importing LLFJSPEnv because
# the environment caches the device and feature dimensions at import time.
configs.enable_op_mixture = False
configs.op_per_job = 5
configs.ll_stability_enable = False
configs.ll_stability_critic_summary = False
configs.fea_pair_input_dim = 8

from common_utils import greedy_select_action
from data_utils import SD2_instance_generator, generate_due_dates
from ll_fjsp_env import LLFJSPEnv
from model.ll_ppo import ll_ppo_initialize


Key = tuple[int, int]


@dataclass
class OpSpec:
    key: Key
    job_id: int
    op_idx: int
    pt_by_machine: np.ndarray
    due: float
    arrival_time: float
    is_old: bool
    original_machine: Optional[int] = None
    original_start: float = 0.0
    original_end: float = 0.0


@dataclass
class Evaluation:
    feasible: bool
    start: dict[Key, float] = field(default_factory=dict)
    end: dict[Key, float] = field(default_factory=dict)
    machine: dict[Key, int] = field(default_factory=dict)
    completion: dict[int, float] = field(default_factory=dict)
    mk: float = math.inf
    td_old: float = math.inf
    td_new: float = math.inf
    td_total: float = math.inf
    objective: float = math.inf
    reason: str = ""


@dataclass
class ScheduleState:
    ops: dict[Key, OpSpec]
    job_sequences: dict[int, list[Key]]
    machine_sequences: list[list[Key]]
    machine_by_key: dict[Key, int]
    active_keys: set[Key]
    locked_keys: set[Key]
    old_keys: set[Key]
    new_keys: set[Key]
    new_job_ids: list[int]
    locked_prefix_len: list[int]
    t_cut: float
    n_machines: int

    def clone(self) -> "ScheduleState":
        return ScheduleState(
            ops=self.ops.copy(),
            job_sequences={jid: list(seq) for jid, seq in self.job_sequences.items()},
            machine_sequences=[list(seq) for seq in self.machine_sequences],
            machine_by_key=dict(self.machine_by_key),
            active_keys=set(self.active_keys),
            locked_keys=set(self.locked_keys),
            old_keys=set(self.old_keys),
            new_keys=set(self.new_keys),
            new_job_ids=list(self.new_job_ids),
            locked_prefix_len=list(self.locked_prefix_len),
            t_cut=self.t_cut,
            n_machines=self.n_machines,
        )

    def insert_new_op(self, key: Key, machine: int, position: int) -> None:
        if key in self.active_keys:
            raise ValueError(f"Operation {key} is already active.")
        self.machine_sequences[machine].insert(position, key)
        self.machine_by_key[key] = int(machine)
        self.active_keys.add(key)

    def remove_new_jobs(self, job_ids: Iterable[int]) -> "ScheduleState":
        removed = set(int(jid) for jid in job_ids)
        result = self.clone()
        removed_keys = {key for key in result.new_keys if result.ops[key].job_id in removed}
        for machine, seq in enumerate(result.machine_sequences):
            result.machine_sequences[machine] = [key for key in seq if key not in removed_keys]
        for key in removed_keys:
            result.machine_by_key.pop(key, None)
            result.active_keys.discard(key)
        return result


@dataclass
class BaseCase:
    seed: int
    init_jobs: int
    n_machines: int
    job_lengths: np.ndarray
    op_pt: np.ndarray
    due_dates: np.ndarray
    old_ops: dict[Key, OpSpec]
    old_job_sequences: dict[int, list[Key]]
    old_machine_sequences: list[list[Key]]
    initial_rows: list[dict[str, Any]]
    initial_mk: float
    initial_td: float
    t_cut: float


@dataclass
class NewGroup:
    new_jobs: int
    job_lengths: np.ndarray
    op_pt: np.ndarray
    work_by_job: dict[int, float]


@dataclass
class Outcome:
    method: str
    feasible: bool
    runtime_ms: float
    evaluation: Optional[Evaluation]
    rows: list[dict[str, Any]]
    notes: str = ""


def _load_policy(path: Path, stability_enabled: bool = False):
    """Load a checkpoint with the feature dimensions it was trained with."""
    old_values = {
        "ll_stability_enable": getattr(configs, "ll_stability_enable", False),
        "ll_stability_critic_summary": getattr(configs, "ll_stability_critic_summary", False),
        "fea_pair_input_dim": getattr(configs, "fea_pair_input_dim", 8),
    }
    configs.ll_stability_enable = bool(stability_enabled)
    configs.ll_stability_critic_summary = False
    configs.fea_pair_input_dim = 13 if stability_enabled else 8
    try:
        ppo = ll_ppo_initialize()
        try:
            state_dict = torch.load(path, map_location=configs.device, weights_only=True)
        except TypeError:
            state_dict = torch.load(path, map_location=configs.device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        ppo.policy.load_state_dict(state_dict, strict=True)
        ppo.policy.eval()
        return ppo
    finally:
        for name, value in old_values.items():
            setattr(configs, name, value)


def _state_action(ppo, state) -> int:
    with torch.no_grad():
        pi, _ = ppo.policy(
            fea_j=state.fea_j_tensor,
            op_mask=state.op_mask_tensor,
            candidate=state.candidate_tensor,
            fea_m=state.fea_m_tensor,
            mch_mask=state.mch_mask_tensor,
            comp_idx=state.comp_idx_tensor,
            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
            fea_pairs=state.fea_pairs_tensor,
        )
        action = greedy_select_action(pi)
    return int(np.asarray(action.detach().cpu()).reshape(-1)[0])


def _run_ppo_schedule(ppo, job_lengths: np.ndarray, op_pt: np.ndarray, due_dates: np.ndarray):
    configs.n_j = int(job_lengths.shape[0])
    env = LLFJSPEnv(int(job_lengths.shape[0]), int(op_pt.shape[1]), stability_enabled=False)
    state = env.set_initial_data(
        [np.asarray(job_lengths, dtype=int)],
        [np.asarray(op_pt, dtype=float)],
        [np.asarray(due_dates, dtype=float)],
        true_due_date_list=[np.asarray(due_dates, dtype=float)],
    )
    done = False
    while not done:
        action = _state_action(ppo, state)
        state, _, done_array, _ = env.step(np.asarray([action], dtype=np.int64))
        done = bool(done_array[0])
    return env


def _job_work(job_lengths: np.ndarray, op_pt: np.ndarray) -> np.ndarray:
    work = np.zeros(int(job_lengths.shape[0]), dtype=float)
    offset = 0
    for jid, length in enumerate(job_lengths.astype(int)):
        for row in range(offset, offset + int(length)):
            values = op_pt[row][op_pt[row] > 0]
            if values.size:
                work[jid] += float(np.mean(values))
        offset += int(length)
    return work


def _new_due_schedule(
    base: BaseCase,
    group: NewGroup,
    k_value: float,
    alpha: Optional[float] = None,
) -> tuple[dict[int, float], float, dict[int, float]]:
    """Build one shared absolute due-date schedule for a benchmark case.

    In the new mode, the due date is a shared multiplier of the old schedule
    horizon.  The same values are passed to every method so the comparison
    remains paired.  The legacy path keeps the previous ``t_cut + k * work``
    definition.
    """
    if alpha is None:
        # Legacy mode keeps the historical workload-based due date.
        due_mk_component = float(base.t_cut)
        due_work_by_job = {
            int(jid): float(k_value) * float(work)
            for jid, work in group.work_by_job.items()
        }
    else:
        # MK-only mode gives every new job in the case the same due date.
        due_mk_component = float(alpha) * float(base.initial_mk)
        due_work_by_job = {int(jid): 0.0 for jid in group.work_by_job}
    due_by_job = {
        int(jid): due_mk_component + float(work_component)
        for jid, work_component in due_work_by_job.items()
    }
    return due_by_job, due_mk_component, due_work_by_job


def _rows_from_env(
    env: LLFJSPEnv,
    job_lengths: np.ndarray,
    op_pt: np.ndarray,
    due_dates: np.ndarray,
    job_id_offset: int = 0,
    time_offset: float = 0.0,
    phase: str = "old",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offsets = np.cumsum(np.r_[0, job_lengths[:-1].astype(int)])
    for local_jid, length in enumerate(job_lengths.astype(int)):
        for op_idx in range(int(length)):
            gid = int(offsets[local_jid] + op_idx)
            machine = int(env.op_assigned_mch[0, gid])
            duration = float(env.true_op_pt[0, gid, machine])
            end = float(env.true_op_ct[0, gid])
            start = end - duration
            rows.append(
                {
                    "job_id": int(job_id_offset + local_jid),
                    "op_idx": int(op_idx),
                    "machine": machine,
                    "start": start + time_offset,
                    "end": end + time_offset,
                    "duration": duration,
                    "due": float(due_dates[local_jid] + time_offset),
                    "phase": phase,
                    "is_old": phase == "old",
                    "locked": False,
                }
            )
    return rows


def _initial_case(ppo, seed: int, init_jobs: int) -> BaseCase:
    configs.n_j = int(init_jobs)
    job_lengths, op_pt, _ = SD2_instance_generator(configs, seed=int(seed), mode="uniform")
    due_dates = generate_due_dates(
        job_lengths,
        op_pt,
        due_date_mode="range3_tight",
        seed=int(seed),
        due_config=configs,
        allow_overdue_injection=False,
    )
    env = _run_ppo_schedule(ppo, job_lengths, op_pt, due_dates)
    rows = _rows_from_env(env, job_lengths, op_pt, due_dates, phase="old")
    initial_mk = max(float(row["end"]) for row in rows)
    completion: dict[int, float] = {}
    for row in rows:
        completion[int(row["job_id"])] = max(completion.get(int(row["job_id"]), 0.0), float(row["end"]))
    initial_td = sum(max(0.0, completion[jid] - float(due_dates[jid])) for jid in completion)

    old_ops: dict[Key, OpSpec] = {}
    old_job_sequences: dict[int, list[Key]] = {}
    for row in rows:
        key = (int(row["job_id"]), int(row["op_idx"]))
        old_ops[key] = OpSpec(
            key=key,
            job_id=key[0],
            op_idx=key[1],
            pt_by_machine=np.asarray(op_pt[sum(int(job_lengths[j]) for j in range(key[0])) + key[1]], dtype=float),
            due=float(due_dates[key[0]]),
            arrival_time=0.0,
            is_old=True,
            original_machine=int(row["machine"]),
            original_start=float(row["start"]),
            original_end=float(row["end"]),
        )
        old_job_sequences.setdefault(key[0], []).append(key)
    old_job_sequences = {jid: sorted(seq, key=lambda key: key[1]) for jid, seq in old_job_sequences.items()}
    old_machine_sequences = [[] for _ in range(int(op_pt.shape[1]))]
    for machine in range(int(op_pt.shape[1])):
        for row in sorted((row for row in rows if int(row["machine"]) == machine), key=lambda row: (row["start"], row["end"], row["job_id"], row["op_idx"])):
            old_machine_sequences[machine].append((int(row["job_id"]), int(row["op_idx"])))
    # The insertion benchmark now starts at time zero.  The full reference
    # schedule is therefore the old backbone; no completed prefix is removed.
    t_cut = 0.0
    return BaseCase(
        seed=int(seed),
        init_jobs=int(init_jobs),
        n_machines=int(op_pt.shape[1]),
        job_lengths=np.asarray(job_lengths, dtype=int),
        op_pt=np.asarray(op_pt, dtype=float),
        due_dates=np.asarray(due_dates, dtype=float),
        old_ops=old_ops,
        old_job_sequences=old_job_sequences,
        old_machine_sequences=old_machine_sequences,
        initial_rows=rows,
        initial_mk=initial_mk,
        initial_td=initial_td,
        t_cut=t_cut,
    )


def _new_group(seed: int, init_jobs: int, new_jobs: int) -> NewGroup:
    generation_seed = int(seed) * 1_000_003 + int(init_jobs) * 10_007 + int(new_jobs) * 101
    configs.n_j = int(new_jobs)
    job_lengths, op_pt, _ = SD2_instance_generator(configs, seed=generation_seed, mode="uniform")
    work = _job_work(job_lengths, op_pt)
    work_by_job = {int(init_jobs + jid): float(value) for jid, value in enumerate(work)}
    return NewGroup(
        new_jobs=int(new_jobs),
        job_lengths=np.asarray(job_lengths, dtype=int),
        op_pt=np.asarray(op_pt, dtype=float),
        work_by_job=work_by_job,
    )


def _make_state(base: BaseCase, group: NewGroup, due_by_job: dict[int, float]) -> ScheduleState:
    ops = dict(base.old_ops)
    job_sequences = {jid: list(seq) for jid, seq in base.old_job_sequences.items()}
    machine_sequences = [list(seq) for seq in base.old_machine_sequences]
    machine_by_key = {key: int(op.original_machine) for key, op in base.old_ops.items()}
    old_keys = set(base.old_ops)
    locked_keys = {
        key for key, op in base.old_ops.items() if float(op.original_start) < float(base.t_cut)
    }
    new_keys: set[Key] = set()
    offset = 0
    for local_jid, length in enumerate(group.job_lengths.astype(int)):
        jid = int(base.init_jobs + local_jid)
        job_sequences[jid] = []
        due = float(due_by_job[jid])
        for op_idx in range(int(length)):
            key = (jid, int(op_idx))
            new_keys.add(key)
            ops[key] = OpSpec(
                key=key,
                job_id=jid,
                op_idx=int(op_idx),
                pt_by_machine=np.asarray(group.op_pt[offset + op_idx], dtype=float),
                due=due,
                arrival_time=float(base.t_cut),
                is_old=False,
            )
            job_sequences[jid].append(key)
        offset += int(length)
    locked_prefix_len = []
    for seq in machine_sequences:
        count = 0
        for key in seq:
            if key in locked_keys:
                count += 1
            else:
                break
        locked_prefix_len.append(count)
    return ScheduleState(
        ops=ops,
        job_sequences=job_sequences,
        machine_sequences=machine_sequences,
        machine_by_key=machine_by_key,
        active_keys=set(old_keys),
        locked_keys=locked_keys,
        old_keys=old_keys,
        new_keys=new_keys,
        new_job_ids=sorted(group.work_by_job),
        locked_prefix_len=locked_prefix_len,
        t_cut=float(base.t_cut),
        n_machines=base.n_machines,
    )


def _topological_order(
    state: ScheduleState,
) -> tuple[Optional[list[Key]], dict[Key, set[Key]], dict[Key, Optional[Key]]]:
    nodes = set(state.active_keys)
    predecessors: dict[Key, set[Key]] = {key: set() for key in nodes}
    successors: dict[Key, set[Key]] = {key: set() for key in nodes}
    machine_predecessors: dict[Key, Optional[Key]] = {}

    def add_edge(before: Key, after: Key) -> None:
        if before not in nodes or after not in nodes or before == after:
            return
        if after not in successors[before]:
            successors[before].add(after)
            predecessors[after].add(before)

    for sequence in state.job_sequences.values():
        active = [key for key in sequence if key in nodes]
        for before, after in zip(active, active[1:]):
            add_edge(before, after)
    for sequence in state.machine_sequences:
        active = [key for key in sequence if key in nodes]
        previous: Optional[Key] = None
        for key in active:
            machine_predecessors[key] = previous
            previous = key
        for before, after in zip(active, active[1:]):
            add_edge(before, after)

    ready = [key for key in nodes if not predecessors[key]]
    heapq.heapify(ready)
    order: list[Key] = []
    remaining = {key: set(value) for key, value in predecessors.items()}
    while ready:
        key = heapq.heappop(ready)
        order.append(key)
        for nxt in sorted(successors[key]):
            remaining[nxt].discard(key)
            if not remaining[nxt]:
                heapq.heappush(ready, nxt)
    if len(order) != len(nodes):
        return None, predecessors, machine_predecessors
    return order, predecessors, machine_predecessors


def _objective(evaluation: Evaluation, mk_weight: float, td_weight: float) -> float:
    return float(mk_weight * evaluation.mk + td_weight * evaluation.td_total)


def _evaluate(state: ScheduleState, mk_weight: float, td_weight: float) -> Evaluation:
    order, predecessors, machine_predecessors = _topological_order(state)
    if order is None:
        return Evaluation(feasible=False, reason="cycle in job/machine precedence graph")
    start: dict[Key, float] = {}
    end: dict[Key, float] = {}
    machine: dict[Key, int] = {}

    for key in order:
        op = state.ops[key]
        assigned = state.machine_by_key.get(key)
        if assigned is None:
            return Evaluation(feasible=False, reason=f"active operation {key} has no machine")
        assigned = int(assigned)
        if assigned < 0 or assigned >= state.n_machines or float(op.pt_by_machine[assigned]) <= 0:
            return Evaluation(feasible=False, reason=f"operation {key} is not eligible on machine {assigned}")
        machine[key] = assigned

        pred_end = max((end[pred] for pred in predecessors[key]), default=0.0)
        previous_key = machine_predecessors.get(key)
        previous_machine_end = end.get(previous_key, 0.0) if previous_key is not None else 0.0

        if op.is_old and key in state.locked_keys:
            if assigned != int(op.original_machine):
                return Evaluation(feasible=False, reason=f"locked operation {key} changed machine")
            if pred_end > float(op.original_start) + 1e-7 or previous_machine_end > float(op.original_start) + 1e-7:
                return Evaluation(feasible=False, reason=f"locked operation {key} was delayed by an inserted predecessor")
            op_start = float(op.original_start)
            op_end = float(op.original_end)
        else:
            lower = max(float(state.t_cut), float(op.arrival_time), pred_end, previous_machine_end)
            # Insertion methods never advance an old future operation. This
            # keeps the comparison focused on delay caused by new jobs.
            if op.is_old:
                lower = max(lower, float(op.original_start))
            op_start = lower
            op_end = op_start + float(op.pt_by_machine[assigned])
        start[key] = op_start
        end[key] = op_end

    completion: dict[int, float] = {}
    for jid, sequence in state.job_sequences.items():
        active = [key for key in sequence if key in state.active_keys]
        if active:
            completion[int(jid)] = float(end[active[-1]])
    old_td = 0.0
    new_td = 0.0
    for jid, completion_time in completion.items():
        tardiness = max(0.0, completion_time - float(state.ops[state.job_sequences[jid][0]].due))
        if jid in {key[0] for key in state.old_keys}:
            old_td += tardiness
        else:
            new_td += tardiness
    result = Evaluation(
        feasible=True,
        start=start,
        end=end,
        machine=machine,
        completion=completion,
        mk=max(end.values(), default=0.0),
        td_old=old_td,
        td_new=new_td,
        td_total=old_td + new_td,
    )
    result.objective = _objective(result, mk_weight, td_weight)
    return result


def _candidate_positions(state: ScheduleState, key: Key, position_cap: int) -> list[tuple[int, int]]:
    op = state.ops[key]
    previous_key: Optional[Key] = None
    sequence = state.job_sequences[op.job_id]
    try:
        op_position = sequence.index(key)
    except ValueError:
        op_position = -1
    if op_position > 0:
        previous_key = sequence[op_position - 1]
    candidates: list[tuple[int, int]] = []
    eligible = np.flatnonzero(np.asarray(op.pt_by_machine) > 0)
    for machine in eligible.astype(int):
        queue = state.machine_sequences[int(machine)]
        lower = int(state.locked_prefix_len[int(machine)])
        if previous_key is not None and state.machine_by_key.get(previous_key) == int(machine):
            lower = max(lower, queue.index(previous_key) + 1)
        positions = list(range(lower, len(queue) + 1))
        if position_cap > 0 and len(positions) > int(position_cap):
            anchor_count = max(2, int(position_cap))
            raw = np.linspace(0, len(positions) - 1, num=anchor_count, dtype=int).tolist()
            positions = sorted({positions[index] for index in raw})
        candidates.extend((int(machine), int(position)) for position in positions)
    return candidates


def _state_signature(state: ScheduleState) -> tuple:
    return tuple(tuple(key for key in sequence if key in state.new_keys) for sequence in state.machine_sequences)


def _job_priority(state: ScheduleState, jid: int) -> tuple[float, float, int]:
    first = state.ops[state.job_sequences[jid][0]]
    work = sum(float(np.mean(op.pt_by_machine[op.pt_by_machine > 0])) for op in (state.ops[key] for key in state.job_sequences[jid]))
    return (float(first.due), -work, int(jid))


def _state_rows(state: ScheduleState, evaluation: Evaluation, method: str) -> list[dict[str, Any]]:
    rows = []
    ordered_keys: list[Key] = []
    seen: set[Key] = set()
    for sequence in state.machine_sequences:
        for key in sequence:
            if key in state.active_keys and key not in seen:
                ordered_keys.append(key)
                seen.add(key)
    for key in sorted(state.active_keys - seen):
        ordered_keys.append(key)
    for key in ordered_keys:
        op = state.ops[key]
        rows.append(
            {
                "job_id": int(op.job_id),
                "op_idx": int(op.op_idx),
                "machine": int(evaluation.machine[key]),
                "start": float(evaluation.start[key]),
                "end": float(evaluation.end[key]),
                "duration": float(evaluation.end[key] - evaluation.start[key]),
                "due": float(op.due),
                "phase": "old" if op.is_old else "new",
                "is_old": bool(op.is_old),
                "locked": bool(key in state.locked_keys),
                "method": method,
            }
        )
    return rows


def _rows_metrics(rows: list[dict[str, Any]], base: BaseCase) -> Evaluation:
    by_job: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_job[int(row["job_id"])].append(row)
    completion = {jid: max(float(row["end"]) for row in job_rows) for jid, job_rows in by_job.items()}
    old_job_ids = set(range(base.init_jobs))
    td_old = sum(max(0.0, completion[jid] - float(base.due_dates[jid])) for jid in old_job_ids if jid in completion)
    td_new = sum(max(0.0, completion[jid] - float(next(row["due"] for row in by_job[jid]))) for jid in completion if jid not in old_job_ids)
    result = Evaluation(
        feasible=True,
        start={(int(row["job_id"]), int(row["op_idx"])): float(row["start"]) for row in rows},
        end={(int(row["job_id"]), int(row["op_idx"])): float(row["end"]) for row in rows},
        machine={(int(row["job_id"]), int(row["op_idx"])): int(row["machine"]) for row in rows},
        completion=completion,
        mk=max(float(row["end"]) for row in rows),
        td_old=td_old,
        td_new=td_new,
        td_total=td_old + td_new,
    )
    return result


def _old_stability_metrics(rows: list[dict[str, Any]], base: BaseCase) -> dict[str, float]:
    current_machine = {
        (int(row["job_id"]), int(row["op_idx"])): int(row["machine"])
        for row in rows
        if bool(row.get("is_old", int(row["job_id"]) < base.init_jobs))
    }
    current_start = {
        (int(row["job_id"]), int(row["op_idx"])): float(row["start"])
        for row in rows
        if bool(row.get("is_old", int(row["job_id"]) < base.init_jobs))
    }
    current_end = {
        (int(row["job_id"]), int(row["op_idx"])): float(row["end"])
        for row in rows
        if bool(row.get("is_old", int(row["job_id"]) < base.init_jobs))
    }
    machine_changes = [
        key for key in base.old_ops
        if current_machine.get(key, base.old_ops[key].original_machine) != base.old_ops[key].original_machine
    ]
    old_flip_count = 0
    for machine, original_sequence in enumerate(base.old_machine_sequences):
        original_positions = {key: index for index, key in enumerate(original_sequence)}
        current_sequence = sorted(
            [
                key for key in ((int(row["job_id"]), int(row["op_idx"])) for row in rows)
                if key in base.old_ops and current_machine.get(key) == machine
            ],
            key=lambda key: (current_start[key], current_end[key], key),
        )
        comparable = [key for key in current_sequence if key in original_positions and base.old_ops[key].original_machine == machine]
        for left_index, left in enumerate(comparable):
            for right in comparable[left_index + 1:]:
                if original_positions[left] > original_positions[right]:
                    old_flip_count += 1
    shifts = [
        abs(current_start[key] - base.old_ops[key].original_start)
        for key in base.old_ops
        if key in current_start and base.old_ops[key].original_start >= base.t_cut
    ]
    if not shifts:
        shifts = [0.0]
    return {
        "old_flip_count": float(old_flip_count),
        "old_machine_change_count": float(len(machine_changes)),
        "old_start_shift_abs_sum": float(sum(shifts)),
        "old_start_shift_mean": float(np.mean(shifts)),
        "old_start_shift_max": float(np.max(shifts)),
        "old_start_shift_q75": float(np.quantile(shifts, 0.75)),
    }


def _subproblem_for_full_ppo(base: BaseCase, group: NewGroup, due_by_job: dict[int, float]):
    sub_lengths: list[int] = []
    sub_pt: list[np.ndarray] = []
    sub_due: list[float] = []
    sub_ready: list[float] = []
    mapping: list[Key] = []
    future_old_keys = []
    for jid in range(base.init_jobs):
        future = [key for key in base.old_job_sequences[jid] if base.old_ops[key].original_start >= base.t_cut]
        if not future:
            continue
        sub_lengths.append(len(future))
        sub_due.append(float(base.due_dates[jid] - base.t_cut))
        previous = base.old_ops[base.old_job_sequences[jid][0]].original_start
        first = future[0]
        previous_key = (jid, first[1] - 1)
        ready_abs = base.t_cut
        if previous_key in base.old_ops:
            ready_abs = max(ready_abs, float(base.old_ops[previous_key].original_end))
        sub_ready.append(float(ready_abs - base.t_cut))
        for key in future:
            sub_pt.append(np.asarray(base.old_ops[key].pt_by_machine, dtype=float))
            mapping.append(key)
            future_old_keys.append(key)
    for local_jid in range(group.new_jobs):
        jid = int(base.init_jobs + local_jid)
        sub_lengths.append(int(group.job_lengths[local_jid]))
        sub_due.append(float(due_by_job[jid] - base.t_cut))
        sub_ready.append(0.0)
        offset = int(np.sum(group.job_lengths[:local_jid]))
        for op_idx in range(int(group.job_lengths[local_jid])):
            sub_pt.append(np.asarray(group.op_pt[offset + op_idx], dtype=float))
            mapping.append((jid, op_idx))
    if not sub_lengths:
        raise RuntimeError("The cut produced no future or new operations.")
    machine_free = np.full(base.n_machines, 0.0, dtype=float)
    for machine in range(base.n_machines):
        locked = [
            base.old_ops[key].original_end
            for key in base.old_machine_sequences[machine]
            if key in base.old_ops and base.old_ops[key].original_start < base.t_cut
        ]
        if locked:
            machine_free[machine] = max(float(base.t_cut), float(max(locked))) - base.t_cut
    return (
        np.asarray(sub_lengths, dtype=int),
        np.asarray(sub_pt, dtype=float),
        np.asarray(sub_due, dtype=float),
        np.asarray(sub_ready, dtype=float),
        machine_free,
        mapping,
    )


def _subproblem_for_ppo_append(base: BaseCase, group: NewGroup, due_by_job: dict[int, float]):
    """Build a PPO subproblem that can only append after the old schedule."""
    lengths = np.asarray(group.job_lengths, dtype=int)
    pt = np.asarray(group.op_pt, dtype=float)
    due_rel = np.asarray(
        [float(due_by_job[base.init_jobs + local_jid] - base.t_cut) for local_jid in range(group.new_jobs)],
        dtype=float,
    )
    ready_rel = np.zeros(group.new_jobs, dtype=float)
    machine_free = np.zeros(base.n_machines, dtype=float)
    for row in base.initial_rows:
        machine = int(row["machine"])
        machine_free[machine] = max(
            machine_free[machine],
            float(row["end"]) - float(base.t_cut),
        )
    mapping = [
        (base.init_jobs + local_jid, op_idx)
        for local_jid, length in enumerate(lengths)
        for op_idx in range(int(length))
    ]
    return lengths, pt, due_rel, ready_rel, machine_free, mapping


def _subproblem_stability_reference(base: BaseCase, mapping: list[Key]) -> dict[str, np.ndarray]:
    """Build the old-queue reference arrays expected by stabilityPPO."""
    op_count = len(mapping)
    ref_mask = np.zeros(op_count, dtype=bool)
    is_new_job_op = np.ones(op_count, dtype=np.float32)
    old_machine = np.full(op_count, -1, dtype=np.int32)
    old_rank = np.full(op_count, -1, dtype=np.int32)
    old_rank_norm = np.zeros(op_count, dtype=np.float32)

    future_old = [
        (sub_idx, key)
        for sub_idx, key in enumerate(mapping)
        if key in base.old_ops
    ]
    by_machine: dict[int, list[tuple[int, Key]]] = defaultdict(list)
    for sub_idx, key in future_old:
        op = base.old_ops[key]
        by_machine[int(op.original_machine)].append((sub_idx, key))

    for machine, items in by_machine.items():
        items.sort(
            key=lambda item: (
                float(base.old_ops[item[1]].original_start),
                float(base.old_ops[item[1]].original_end),
                item[1],
            )
        )
        denom = max(len(items) - 1, 1)
        for rank, (sub_idx, _) in enumerate(items):
            ref_mask[sub_idx] = True
            is_new_job_op[sub_idx] = 0.0
            old_machine[sub_idx] = int(machine)
            old_rank[sub_idx] = int(rank)
            old_rank_norm[sub_idx] = float(rank) / float(denom)

    return {
        "ref_mask": ref_mask,
        "is_new_job_op": is_new_job_op,
        "old_machine": old_machine,
        "old_rank": old_rank,
        "old_rank_norm": old_rank_norm,
    }


def _full_ppo_outcome(
    ppo,
    base: BaseCase,
    group: NewGroup,
    due_by_job: dict[int, float],
    mk_weight: float,
    td_weight: float,
    method_name: str,
    stability_enabled: bool,
) -> Outcome:
    started = time.perf_counter()
    try:
        lengths, pt, due_rel, ready_rel, machine_free_rel, mapping = _subproblem_for_full_ppo(base, group, due_by_job)
        configs.n_j = int(lengths.shape[0])
        reference = _subproblem_stability_reference(base, mapping) if stability_enabled else None
        env = LLFJSPEnv(
            int(lengths.shape[0]),
            base.n_machines,
            stability_enabled=bool(stability_enabled),
        )
        state = env.set_initial_data(
            [lengths],
            [pt],
            [due_rel],
            true_due_date_list=[due_rel],
            release_time_list=[ready_rel],
            initial_true_mch_free_time_list=[machine_free_rel],
            initial_true_candidate_free_time_list=[ready_rel],
            time_origin_list=[0.0],
            stability_reference=[reference] if reference is not None else None,
        )
        done = False
        while not done:
            action = _state_action(ppo, state)
            state, _, done_array, _ = env.step(np.asarray([action], dtype=np.int64))
            done = bool(done_array[0])
        future_rows: list[dict[str, Any]] = []
        offsets = np.cumsum(np.r_[0, lengths[:-1].astype(int)])
        for sub_jid, length in enumerate(lengths.astype(int)):
            for op_idx in range(int(length)):
                gid = int(offsets[sub_jid] + op_idx)
                key = mapping[gid]
                machine = int(env.op_assigned_mch[0, gid])
                duration = float(env.true_op_pt[0, gid, machine])
                end = float(env.true_op_ct[0, gid]) + base.t_cut
                start = end - duration
                if key in base.old_ops:
                    due = float(base.due_dates[key[0]])
                    is_old = True
                    locked = False
                else:
                    due = float(due_by_job[key[0]])
                    is_old = False
                    locked = False
                future_rows.append(
                    {
                        "job_id": int(key[0]),
                        "op_idx": int(key[1]),
                        "machine": machine,
                        "start": start,
                        "end": end,
                        "duration": duration,
                        "due": due,
                        "phase": "old" if is_old else "new",
                        "is_old": is_old,
                        "locked": locked,
                        "method": method_name,
                    }
                )
        locked_rows = []
        for row in base.initial_rows:
            key = (int(row["job_id"]), int(row["op_idx"]))
            if base.old_ops[key].original_start < base.t_cut:
                copied = dict(row)
                copied["locked"] = True
                copied["method"] = method_name
                locked_rows.append(copied)
        rows = locked_rows + future_rows
        evaluation = _rows_metrics(rows, base)
        evaluation.objective = _objective(evaluation, mk_weight, td_weight)
        return Outcome(
            method=method_name,
            feasible=True,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            evaluation=evaluation,
            rows=rows,
        )
    except Exception as exc:  # Keep failed cases visible in the CSV/report.
        return Outcome(
            method=method_name,
            feasible=False,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            evaluation=None,
            rows=[],
            notes=f"{type(exc).__name__}: {exc}",
        )


def _ppo_append_outcome(
    ppo,
    base: BaseCase,
    group: NewGroup,
    due_by_job: dict[int, float],
    mk_weight: float,
    td_weight: float,
    method_name: str = "ppo_append",
) -> Outcome:
    """Schedule only new jobs with PPO after every old machine queue tail."""
    started = time.perf_counter()
    try:
        lengths, pt, due_rel, ready_rel, machine_free_rel, mapping = _subproblem_for_ppo_append(
            base,
            group,
            due_by_job,
        )
        configs.n_j = int(lengths.shape[0])
        env = LLFJSPEnv(int(lengths.shape[0]), base.n_machines, stability_enabled=False)
        state = env.set_initial_data(
            [lengths],
            [pt],
            [due_rel],
            true_due_date_list=[due_rel],
            release_time_list=[ready_rel],
            initial_true_mch_free_time_list=[machine_free_rel],
            initial_true_candidate_free_time_list=[ready_rel],
            time_origin_list=[0.0],
        )
        done = False
        while not done:
            action = _state_action(ppo, state)
            state, _, done_array, _ = env.step(np.asarray([action], dtype=np.int64))
            done = bool(done_array[0])

        rows = []
        for row in base.initial_rows:
            copied = dict(row)
            copied["method"] = method_name
            rows.append(copied)
        offsets = np.cumsum(np.r_[0, lengths[:-1].astype(int)])
        for local_jid, length in enumerate(lengths):
            for op_idx in range(int(length)):
                gid = int(offsets[local_jid] + op_idx)
                jid, _ = mapping[gid]
                machine = int(env.op_assigned_mch[0, gid])
                duration = float(env.true_op_pt[0, gid, machine])
                end = float(env.true_op_ct[0, gid]) + float(base.t_cut)
                rows.append(
                    {
                        "job_id": int(jid),
                        "op_idx": int(op_idx),
                        "machine": machine,
                        "start": end - duration,
                        "end": end,
                        "duration": duration,
                        "due": float(due_by_job[jid]),
                        "phase": "new",
                        "is_old": False,
                        "locked": False,
                        "method": method_name,
                    }
                )
        evaluation = _rows_metrics(rows, base)
        evaluation.objective = _objective(evaluation, mk_weight, td_weight)
        return Outcome(
            method=method_name,
            feasible=True,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            evaluation=evaluation,
            rows=rows,
        )
    except Exception as exc:  # Keep failed cases visible in the CSV/report.
        return Outcome(
            method=method_name,
            feasible=False,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            evaluation=None,
            rows=[],
            notes=f"{type(exc).__name__}: {exc}",
        )


def _heuristic_outcome(
    method: str,
    state: ScheduleState,
    args: argparse.Namespace,
    seed: int,
) -> Outcome:
    started = time.perf_counter()
    result: Optional[tuple[ScheduleState, Evaluation]] = None
    notes = ""
    if method == "ga_insertion":
        from insertion_search_ga import solve

        final_state, evaluation, stats = solve(
            state, seed=seed,
            population_size=args.ga_population_size,
            generations=args.ga_generations,
            crossover_rate=args.ga_crossover_rate,
            repair_attempts=args.ga_repair_attempts,
            elite_count=args.ga_elite_count,
        )
        result = (final_state, evaluation)
        notes = json.dumps(stats, sort_keys=True)
    elif method in {"tabu_insertion", "tabu_insertion_random_shortlist"}:
        from insertion_search_tabu import solve

        final_state, evaluation, stats = solve(
            state,
            seed=seed,
            iterations=args.tabu_iterations,
            tabu_tenure=args.tabu_tenure,
            max_candidate_moves=args.tabu_max_candidate_moves,
            op_sample=args.tabu_op_sample,
            position_cap=args.tabu_position_cap,
            position_selection="random",
        )
        result = (final_state, evaluation)
        notes = json.dumps(stats, sort_keys=True)
    elif method in {
        "inc_all",
        "inc_dual_local",
        "greedy_insertion",
        "greedy_insertion_no_relocate",
        "greedy_insertion_due_only",
        "greedy_insertion_random_only",
        "greedy_insertion_random_shortlist",
        "frontier2",
    }:
        # Reuse the audited optimized insertion implementations while keeping
        # case generation, PPO evaluation, details, and Gantt export unified.
        from insertion_search_variants import solve_variant

        result = solve_variant(state, method, seed)
    elif method in {"inc_multistart_beam3_local", "inc_multistart_beam5_local"}:
        # Experimental copies of insertion with bounded Beam search.
        from insertion_search_beam_variants import solve_variant

        result = solve_variant(state, method, seed)
    elif method == "inc_multistart_diverse_beam2_local":
        # Beam-2 that keeps the best partial state and one structurally distinct state.
        from insertion_search_diverse_beam_variants import solve_variant

        result = solve_variant(state, method, seed)
    elif method == "inc_multistart_tdaware_local":
        # Experimental copy that unions time-based and exact TD-based slots.
        from insertion_search_tdaware_variants import solve_variant

        result = solve_variant(state, method, seed)
    elif method == "inc_multistart_order_local":
        # Experimental copy with a larger portfolio of job insertion orders.
        from insertion_search_order_variants import solve_variant

        result = solve_variant(state, method, seed)
    elif method == "inc_multistart_oldtd_local":
        # Experimental copy with exact old-job-TD-aware relocation candidates.
        from insertion_search_oldtd_variants import solve_variant

        result = solve_variant(state, method, seed)
    else:
        raise ValueError(f"Unknown heuristic method: {method}")
    if result is None:
        notes = "no feasible complete insertion found"
        return Outcome(method, False, (time.perf_counter() - started) * 1000.0, None, [], notes)
    final_state, evaluation = result
    rows = _state_rows(final_state, evaluation, method)
    return Outcome(method, True, (time.perf_counter() - started) * 1000.0, evaluation, rows, notes)


def _case_id(
    seed: int,
    init_jobs: int,
    new_jobs: int,
    k_value: float,
    due_group: str = "",
    alpha: Optional[float] = None,
) -> str:
    k_text = f"{abs(float(k_value)):.4f}".rstrip("0").rstrip(".")
    k_label = f"p{k_text.replace('.', 'p')}" if k_value >= 0 else f"m{k_text.replace('.', 'p')}"
    alpha_label = ""
    if alpha is not None:
        alpha_label = f"_a{float(alpha):.4f}".replace(".", "p")
    suffix = f"_{due_group}" if due_group else ""
    return f"seed{int(seed):02d}_init{int(init_jobs)}_new{int(new_jobs)}{suffix}{alpha_label}_k{k_label}"


def _float(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        return f"{float(value):.6f}"
    return str(value)


def _summary_row(
    base: BaseCase,
    group: NewGroup,
    k_value: float,
    alpha: Optional[float],
    due_mk_component: float,
    due_work_by_job: dict[int, float],
    due_by_job: dict[int, float],
    outcome: Outcome,
    mk_weight: float,
    td_weight: float,
    due_group: str = "",
) -> dict[str, Any]:
    case_id = _case_id(base.seed, base.init_jobs, group.new_jobs, k_value, due_group, alpha)
    due_work_values = list(due_work_by_job.values())
    due_values = list(due_by_job.values())
    row: dict[str, Any] = {
        "case_id": case_id,
        "seed": base.seed,
        "init_jobs": base.init_jobs,
        "new_jobs": group.new_jobs,
        "due_group": due_group,
        "k": k_value,
        "due_alpha": "" if alpha is None else float(alpha),
        "due_mk_component": due_mk_component,
        "due_work_min": min(due_work_values) if due_work_values else "",
        "due_work_mean": float(np.mean(due_work_values)) if due_work_values else "",
        "due_work_max": max(due_work_values) if due_work_values else "",
        "new_due_min": min(due_values) if due_values else "",
        "new_due_mean": float(np.mean(due_values)) if due_values else "",
        "new_due_max": max(due_values) if due_values else "",
        "tcut_ratio": float(base.t_cut / max(base.initial_mk, 1e-8)),
        "t_cut": base.t_cut,
        "arrival_time_min": base.t_cut,
        "arrival_time_max": base.t_cut,
        "method": outcome.method,
        "feasible": int(outcome.feasible),
        "runtime_ms": outcome.runtime_ms,
        "mk_before": base.initial_mk,
        "td_old_before": base.initial_td,
        "mk_after": "",
        "td_old_after": "",
        "td_new_after": "",
        "td_total_after": "",
        "delta_mk": "",
        "delta_td_old": "",
        "delta_td_total": "",
        "old_flip_count": "",
        "old_machine_change_count": "",
        "old_start_shift_abs_sum": "",
        "old_start_shift_mean": "",
        "old_start_shift_max": "",
        "old_start_shift_q75": "",
        "objective_after": "",
        "notes": outcome.notes,
    }
    if outcome.feasible and outcome.evaluation is not None:
        evaluation = outcome.evaluation
        stability = _old_stability_metrics(outcome.rows, base)
        row.update(
            {
                "mk_after": evaluation.mk,
                "td_old_after": evaluation.td_old,
                "td_new_after": evaluation.td_new,
                "td_total_after": evaluation.td_total,
                "delta_mk": evaluation.mk - base.initial_mk,
                "delta_td_old": evaluation.td_old - base.initial_td,
                "delta_td_total": evaluation.td_total - base.initial_td,
                **stability,
                "objective_after": _objective(evaluation, mk_weight, td_weight),
            }
        )
    return row


def _detail_rows(base: BaseCase, case_id: str, method: str, view: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        result.append(
            {
                "case_id": case_id,
                "seed": base.seed,
                "init_jobs": base.init_jobs,
                "method": method,
                "view": view,
                "job_id": row["job_id"],
                "op_idx": row["op_idx"],
                "machine": row["machine"],
                "start": row["start"],
                "end": row["end"],
                "duration": row["duration"],
                "due": row["due"],
                "phase": row.get("phase", ""),
                "is_old": int(bool(row.get("is_old", int(row["job_id"]) < base.init_jobs))),
                "locked": int(bool(row.get("locked", False))),
            }
        )
    return result


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    array = np.asarray(values, dtype=float)
    return float(np.mean(array)), float(np.std(array, ddof=0))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _float(row.get(key, "")) for key in fieldnames})


def _write_method_summary(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "method", "cases", "feasible_rate", "runtime_ms_mean", "runtime_ms_std",
        "mk_after_mean", "mk_after_std", "td_old_before_mean", "td_old_before_std",
        "td_old_after_mean", "td_old_after_std",
        "td_new_after_mean", "td_new_after_std", "td_total_after_mean", "td_total_after_std",
        "old_flip_mean", "old_flip_std", "old_mchg_mean", "old_mchg_std",
        "old_start_shift_abs_sum_mean", "old_start_shift_abs_sum_std",
        "old_shift_mean", "old_shift_std", "objective_mean", "objective_std",
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    summary = []
    for method, items in sorted(grouped.items()):
        feasible = [item for item in items if int(item["feasible"])]
        def vals(name: str) -> list[float]:
            return [float(item[name]) for item in feasible if item.get(name, "") not in ("", None)]
        runtime_mean, runtime_std = _mean_std([float(item["runtime_ms"]) for item in items])
        data = {
            "method": method,
            "cases": len(items),
            "feasible_rate": len(feasible) / max(1, len(items)),
            "runtime_ms_mean": runtime_mean,
            "runtime_ms_std": runtime_std,
        }
        for source, target in [
            ("mk_after", "mk_after"),
            ("td_old_before", "td_old_before"),
            ("td_old_after", "td_old_after"),
            ("td_new_after", "td_new_after"),
            ("td_total_after", "td_total_after"),
            ("old_flip_count", "old_flip"),
            ("old_machine_change_count", "old_mchg"),
            ("old_start_shift_abs_sum", "old_start_shift_abs_sum"),
            ("old_start_shift_mean", "old_shift"),
            ("objective_after", "objective"),
        ]:
            mean, std = _mean_std(vals(source))
            data[f"{target}_mean"] = mean
            data[f"{target}_std"] = std
        summary.append(data)
    _write_csv(path, summary, fields)
    return summary


def _write_due_method_summary(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate outcomes separately for urgent and normal due-date groups."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        due_group = str(row.get("due_group", "unknown") or "unknown")
        grouped[(due_group, str(row["method"]))].append(row)
    fields = [
        "due_group", "method", "cases", "feasible_rate", "runtime_ms_mean",
        "mk_after_mean", "td_old_before_mean", "td_old_after_mean", "td_new_after_mean", "td_total_after_mean",
        "old_flip_mean", "old_mchg_mean", "old_start_shift_abs_sum_mean",
    ]
    result = []
    for (due_group, method), items in sorted(grouped.items()):
        feasible = [item for item in items if int(item["feasible"])]

        def values(name: str) -> list[float]:
            return [float(item[name]) for item in feasible if item.get(name, "") not in ("", None)]

        result.append(
            {
                "due_group": due_group,
                "method": method,
                "cases": len(items),
                "feasible_rate": len(feasible) / max(1, len(items)),
                "runtime_ms_mean": _mean_std([float(item["runtime_ms"]) for item in items])[0],
                "mk_after_mean": _mean_std(values("mk_after"))[0],
                "td_old_before_mean": _mean_std(values("td_old_before"))[0],
                "td_old_after_mean": _mean_std(values("td_old_after"))[0],
                "td_new_after_mean": _mean_std(values("td_new_after"))[0],
                "td_total_after_mean": _mean_std(values("td_total_after"))[0],
                "old_flip_mean": _mean_std(values("old_flip_count"))[0],
                "old_mchg_mean": _mean_std(values("old_machine_change_count"))[0],
                "old_start_shift_abs_sum_mean": _mean_std(values("old_start_shift_abs_sum"))[0],
            }
        )
    _write_csv(path, result, fields)
    return result


def _write_group_summary(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate outcomes by inserted-job count, k, and method."""
    grouped: dict[tuple[int, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["new_jobs"]), float(row["k"]), str(row["method"]))].append(row)
    fields = [
        "new_jobs", "k", "method", "cases", "feasible_rate", "runtime_ms_mean",
        "mk_after_mean", "td_old_before_mean", "td_old_after_mean", "td_new_after_mean", "td_total_after_mean",
        "old_flip_mean", "old_mchg_mean", "old_start_shift_abs_sum_mean",
    ]
    result = []
    for (new_jobs, k_value, method), items in sorted(grouped.items()):
        feasible = [item for item in items if int(item["feasible"])]
        def values(name: str) -> list[float]:
            return [float(item[name]) for item in feasible if item.get(name, "") not in ("", None)]
        result.append(
            {
                "new_jobs": new_jobs,
                "k": k_value,
                "method": method,
                "cases": len(items),
                "feasible_rate": len(feasible) / max(1, len(items)),
                "runtime_ms_mean": _mean_std([float(item["runtime_ms"]) for item in items])[0],
                "mk_after_mean": _mean_std(values("mk_after"))[0],
                "td_old_before_mean": _mean_std(values("td_old_before"))[0],
                "td_old_after_mean": _mean_std(values("td_old_after"))[0],
                "td_new_after_mean": _mean_std(values("td_new_after"))[0],
                "td_total_after_mean": _mean_std(values("td_total_after"))[0],
                "old_flip_mean": _mean_std(values("old_flip_count"))[0],
                "old_mchg_mean": _mean_std(values("old_machine_change_count"))[0],
                "old_start_shift_abs_sum_mean": _mean_std(values("old_start_shift_abs_sum"))[0],
            }
        )
    _write_csv(path, result, fields)
    return result


_NEW_JOB_METHODS = (
    "full_ppo_reference",
    "greedy_insertion_no_relocate",
    "greedy_insertion_due_only",
    "greedy_insertion_random_only",
    "greedy_insertion",
    "greedy_insertion_random_shortlist",
    "tabu_insertion",
    "tabu_insertion_random_shortlist",
)
_NEW_JOB_PREFIXES = {
    "full_ppo_reference": "ppo",
    "greedy_insertion_no_relocate": "greedy_no_relocate",
    "greedy_insertion_due_only": "greedy_due_only",
    "greedy_insertion_random_only": "greedy_random_only",
    "greedy_insertion": "greedy",
    "greedy_insertion_random_shortlist": "greedy_random_shortlist",
    "tabu_insertion": "tabu",
    "tabu_insertion_random_shortlist": "tabu_random_shortlist",
}


def _new_job_method_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize the requested methods separately for each new-job count."""
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        method = _canonical_method(row["method"])
        if method in _NEW_JOB_METHODS:
            grouped[(int(row["new_jobs"]), method)].append(row)

    result = []
    method_order = {method: index for index, method in enumerate(_NEW_JOB_METHODS)}
    for (new_jobs, method), items in sorted(
        grouped.items(), key=lambda item: (item[0][0], method_order[item[0][1]])
    ):
        feasible = [item for item in items if int(item["feasible"])]

        def values(name: str) -> list[float]:
            return [
                float(item[name])
                for item in feasible
                if item.get(name, "") not in ("", None)
            ]

        row: dict[str, Any] = {
            "new_jobs": new_jobs,
            "method": method,
            "cases": len(items),
            "feasible_rate": len(feasible) / max(1, len(items)),
            "runtime_ms_mean": _mean_std([float(item["runtime_ms"]) for item in items])[0],
            "runtime_ms_std": _mean_std([float(item["runtime_ms"]) for item in items])[1],
        }
        for source, target in (
            ("mk_after", "mk"),
            ("td_old_after", "td_old"),
            ("td_new_after", "td_new"),
            ("td_total_after", "td_total"),
            ("old_start_shift_abs_sum", "start_abs_sum"),
            ("old_flip_count", "flip"),
            ("old_machine_change_count", "machine_change"),
        ):
            mean, std = _mean_std(values(source))
            row[f"{target}_mean"] = mean
            row[f"{target}_std"] = std
        result.append(row)
    return result


def _write_new_job_summary(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "new_jobs", "method", "cases", "feasible_rate",
        "mk_mean", "mk_std", "td_old_mean", "td_old_std",
        "td_new_mean", "td_new_std", "td_total_mean", "td_total_std",
        "runtime_ms_mean", "runtime_ms_std",
        "start_abs_sum_mean", "start_abs_sum_std",
        "flip_mean", "flip_std", "machine_change_mean", "machine_change_std",
    ]
    result = _new_job_method_rows(rows)
    _write_csv(path, result, fields)
    return result


def _write_new_job_comparison(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write one wide row for each new-job count and requested method."""
    long_rows = _new_job_method_rows(rows)
    by_key = {(int(row["new_jobs"]), str(row["method"])): row for row in long_rows}
    new_job_counts = sorted({int(row["new_jobs"]) for row in rows})
    fields = ["new_jobs", "cases"]
    metrics = (
        ("feasible_rate", "feasible_rate"),
        ("mk", "mk"),
        ("td_total", "td"),
        ("runtime_ms", "runtime_ms"),
        ("start_abs_sum", "start_abs_sum"),
        ("flip", "flip"),
        ("machine_change", "machine_change"),
    )
    for method in _NEW_JOB_METHODS:
        prefix = _NEW_JOB_PREFIXES[method]
        for source, target in metrics:
            if source == "feasible_rate":
                fields.append(f"{prefix}_{target}")
            else:
                fields.extend((f"{prefix}_{target}_mean", f"{prefix}_{target}_std"))

    result = []
    for new_jobs in new_job_counts:
        case_ids = {
            str(row["case_id"])
            for row in rows
            if int(row["new_jobs"]) == new_jobs
        }
        item: dict[str, Any] = {"new_jobs": new_jobs, "cases": len(case_ids)}
        for method in _NEW_JOB_METHODS:
            prefix = _NEW_JOB_PREFIXES[method]
            source_row = by_key.get((new_jobs, method), {})
            for source, target in metrics:
                if source == "feasible_rate":
                    item[f"{prefix}_{target}"] = source_row.get(source, "")
                else:
                    item[f"{prefix}_{target}_mean"] = source_row.get(f"{source}_mean", "")
                    item[f"{prefix}_{target}_std"] = source_row.get(f"{source}_std", "")
        result.append(item)
    _write_csv(path, result, fields)


def _write_due_newjob_comparison(path: Path, rows: list[dict[str, Any]]) -> None:
    """Compare paired feasible cases across methods actually present in each group."""
    method_order = (
        "full_ppo_reference",
        "greedy_insertion_no_relocate",
        "greedy_insertion_due_only",
        "greedy_insertion_random_only",
        "greedy_insertion",
        "greedy_insertion_random_shortlist",
        "tabu_insertion",
        "tabu_insertion_random_shortlist",
        "ga_insertion",
        "ppo_append",
    )
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    before_by_group: dict[tuple[int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        new_jobs = int(row["new_jobs"])
        due_group = str(row.get("due_group", "unknown") or "unknown")
        grouped[(new_jobs, due_group, _canonical_method(row["method"]))].append(row)
        before_by_group[(new_jobs, due_group)].setdefault(str(row["case_id"]), row)

    fields = [
        "new_jobs", "due_group", "cases", "before_mk", "before_td",
        "ppo_replan_mk", "ppo_replan_td", "ppo_replan_runtime_ms",
        "greedy_insertion_no_relocate_mk", "greedy_insertion_no_relocate_td", "greedy_insertion_no_relocate_runtime_ms",
        "greedy_insertion_due_only_mk", "greedy_insertion_due_only_td", "greedy_insertion_due_only_runtime_ms",
        "greedy_insertion_random_only_mk", "greedy_insertion_random_only_td", "greedy_insertion_random_only_runtime_ms",
        "greedy_insertion_mk", "greedy_insertion_td", "greedy_insertion_runtime_ms",
        "greedy_insertion_random_shortlist_mk", "greedy_insertion_random_shortlist_td", "greedy_insertion_random_shortlist_runtime_ms",
        "tabu_insertion_mk", "tabu_insertion_td", "tabu_insertion_runtime_ms",
        "tabu_insertion_random_shortlist_mk", "tabu_insertion_random_shortlist_td", "tabu_insertion_random_shortlist_runtime_ms",
        "ga_insertion_mk", "ga_insertion_td", "ga_insertion_runtime_ms",
        "ppo_append_mk", "ppo_append_td", "ppo_append_runtime_ms",
    ]
    groups = sorted({(new_jobs, due_group) for new_jobs, due_group, _ in grouped}, key=lambda item: (item[0], item[1]))
    result = []
    for new_jobs, due_group in groups:
        present = [method for method in method_order if (new_jobs, due_group, method) in grouped]
        feasible_ids = [
            {str(entry["case_id"]) for entry in grouped[(new_jobs, due_group, method)] if int(entry["feasible"])}
            for method in present
        ]
        paired_ids = set.intersection(*feasible_ids) if feasible_ids else set()
        before_items = [entry for case_id, entry in before_by_group[(new_jobs, due_group)].items() if case_id in paired_ids]
        item = {
            "new_jobs": new_jobs,
            "due_group": due_group,
            "before_mk": _mean_std([float(entry["mk_before"]) for entry in before_items])[0],
            "before_td": _mean_std([float(entry["td_old_before"]) for entry in before_items])[0],
        }
        for method in method_order:
            entries = [entry for entry in grouped.get((new_jobs, due_group, method), []) if int(entry["feasible"]) and str(entry["case_id"]) in paired_ids]
            prefix = {
                "full_ppo_reference": "ppo_replan",
                "greedy_insertion_no_relocate": "greedy_insertion_no_relocate",
                "greedy_insertion_due_only": "greedy_insertion_due_only",
                "greedy_insertion_random_only": "greedy_insertion_random_only",
                "greedy_insertion": "greedy_insertion",
                "greedy_insertion_random_shortlist": "greedy_insertion_random_shortlist",
                "tabu_insertion": "tabu_insertion",
                "tabu_insertion_random_shortlist": "tabu_insertion_random_shortlist",
                "ga_insertion": "ga_insertion",
                "ppo_append": "ppo_append",
            }[method]
            for source, target in (
                ("mk_after", "mk"),
                ("td_total_after", "td"),
                ("runtime_ms", "runtime_ms"),
            ):
                item[f"{prefix}_{target}"] = _mean_std([float(entry[source]) for entry in entries])[0] if entries else float("nan")
        item["cases"] = len(paired_ids)
        result.append(item)
    _write_csv(path, result, fields)


def _write_top_ppo_insertion_gap(path: Path, rows: list[dict[str, Any]], limit: int = 5) -> None:
    """Export the cases where fixed-backbone insertion loses most TD to full PPO replan."""
    method_order = (
        "full_ppo_reference",
        "greedy_insertion_no_relocate",
        "greedy_insertion_due_only",
        "greedy_insertion_random_only",
        "greedy_insertion",
        "greedy_insertion_random_shortlist",
        "tabu_insertion",
        "tabu_insertion_random_shortlist",
        "ga_insertion",
        "ppo_append",
    )
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        method = _canonical_method(row["method"])
        if method in method_order:
            by_case[str(row["case_id"])][method] = row

    fields = [
        "case_id", "seed", "new_jobs", "due_group", "k", "before_mk", "before_td",
        "ppo_replan_mk", "ppo_replan_td", "ppo_replan_runtime_ms",
        "greedy_insertion_no_relocate_mk", "greedy_insertion_no_relocate_td", "greedy_insertion_no_relocate_runtime_ms",
        "greedy_insertion_due_only_mk", "greedy_insertion_due_only_td", "greedy_insertion_due_only_runtime_ms",
        "greedy_insertion_random_only_mk", "greedy_insertion_random_only_td", "greedy_insertion_random_only_runtime_ms",
        "greedy_insertion_mk", "greedy_insertion_td", "greedy_insertion_runtime_ms",
        "ppo_append_mk", "ppo_append_td", "ppo_append_runtime_ms",
        "greedy_insertion_random_shortlist_mk", "greedy_insertion_random_shortlist_td", "greedy_insertion_random_shortlist_runtime_ms",
        "greedy_insertion_no_relocate_minus_ppo_td",
        "greedy_insertion_minus_ppo_td",
        "greedy_insertion_random_shortlist_minus_ppo_td",
        "tabu_insertion_mk", "tabu_insertion_td", "tabu_insertion_runtime_ms",
        "tabu_insertion_minus_ppo_td",
        "tabu_insertion_random_shortlist_mk", "tabu_insertion_random_shortlist_td", "tabu_insertion_random_shortlist_runtime_ms",
        "tabu_insertion_random_shortlist_minus_ppo_td",
        "ga_insertion_mk", "ga_insertion_td", "ga_insertion_runtime_ms",
        "ga_insertion_minus_ppo_td", "comparison_method", "insertion_minus_ppo_td",
    ]
    candidates = []
    for case_id, outcomes in by_case.items():
        if "full_ppo_reference" not in outcomes or not int(outcomes["full_ppo_reference"]["feasible"]):
            continue
        for method in (
            "greedy_insertion_no_relocate",
            "greedy_insertion_due_only",
            "greedy_insertion_random_only",
            "greedy_insertion",
            "greedy_insertion_random_shortlist",
            "tabu_insertion",
            "tabu_insertion_random_shortlist",
            "ga_insertion",
        ):
            if method in outcomes and int(outcomes[method]["feasible"]):
                gap = float(outcomes[method]["td_total_after"]) - float(outcomes["full_ppo_reference"]["td_total_after"])
                candidates.append((gap, case_id, method, outcomes))

    result = []
    counts: dict[str, int] = defaultdict(int)
    for gap, case_id, comparison_method, outcomes in sorted(candidates, key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True):
        if counts[comparison_method] >= limit:
            continue
        counts[comparison_method] += 1
        reference = outcomes["full_ppo_reference"]
        item = {
            "case_id": case_id,
            "seed": int(reference["seed"]),
            "new_jobs": int(reference["new_jobs"]),
            "due_group": str(reference["due_group"]),
            "k": float(reference["k"]),
            "before_mk": float(reference["mk_before"]),
            "before_td": float(reference["td_old_before"]),
            "comparison_method": comparison_method,
            "insertion_minus_ppo_td": gap,
        }
        for method, prefix in (
            ("full_ppo_reference", "ppo_replan"),
            ("greedy_insertion_no_relocate", "greedy_insertion_no_relocate"),
            ("greedy_insertion_due_only", "greedy_insertion_due_only"),
            ("greedy_insertion_random_only", "greedy_insertion_random_only"),
            ("greedy_insertion", "greedy_insertion"),
            ("greedy_insertion_random_shortlist", "greedy_insertion_random_shortlist"),
            ("tabu_insertion", "tabu_insertion"),
            ("tabu_insertion_random_shortlist", "tabu_insertion_random_shortlist"),
            ("ga_insertion", "ga_insertion"),
            ("ppo_append", "ppo_append"),
        ):
            outcome = outcomes.get(method)
            if outcome is None or not int(outcome["feasible"]):
                continue
            item[f"{prefix}_mk"] = float(outcome["mk_after"])
            item[f"{prefix}_td"] = float(outcome["td_total_after"])
            item[f"{prefix}_runtime_ms"] = float(outcome["runtime_ms"])
            if method in (
                "greedy_insertion_no_relocate",
                "greedy_insertion_due_only",
                "greedy_insertion_random_only",
                "greedy_insertion",
                "greedy_insertion_random_shortlist",
                "tabu_insertion",
                "tabu_insertion_random_shortlist",
                "ga_insertion",
            ):
                item[f"{prefix}_minus_ppo_td"] = float(outcome["td_total_after"]) - float(reference["td_total_after"])
        result.append(item)
    _write_csv(path, result, fields)


def _plot_case(path: Path, base: BaseCase, case_id: str, outcome_rows: dict[str, list[dict[str, Any]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["before"] + [method for method in outcome_rows if method != "before"]
    fig, axes = plt.subplots(len(methods), 1, figsize=(18, max(8, 3.2 * len(methods))), sharex=True)
    if len(methods) == 1:
        axes = [axes]
    colors = plt.get_cmap("tab20")
    for ax, method in zip(axes, methods):
        rows = outcome_rows[method]
        for row in rows:
            start = float(row["start"])
            duration = max(0.01, float(row["end"]) - start)
            jid = int(row["job_id"])
            color = colors(jid % 20)
            alpha = 0.45 if bool(row.get("locked", False)) else 0.85
            is_old = bool(row.get("is_old", jid < base.init_jobs))
            ax.barh(
                int(row["machine"]),
                duration,
                left=start,
                height=0.75,
                color=color,
                alpha=alpha,
                edgecolor="none" if is_old else "black",
                linewidth=0.0 if is_old else 1.25,
            )
        ax.set_ylabel("M")
        ax.set_yticks(range(base.n_machines))
        ax.set_title("Initial schedule" if method == "before" else method)
        ax.grid(axis="x", alpha=0.25)
    axes[-1].set_xlabel("Absolute time")
    fig.suptitle(f"Urgent insertion benchmark | {case_id} | arrival time = 0")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _write_report(
    path: Path,
    args: argparse.Namespace,
    summary: list[dict[str, Any]],
    method_summary: list[dict[str, Any]],
    new_job_summary: list[dict[str, Any]],
    case_count: int,
    output_dir: Path,
) -> None:
    available_methods = {str(row["method"]) for row in summary}
    reference_method = "full_ppo_reference" if "full_ppo_reference" in available_methods else "full_ppo"
    stability_method = "full_ppo_stability" if "full_ppo_stability" in available_methods else None
    reference_model_display = args.model_path or args.reference_model_path
    method_labels = {
        "inc_all": "Optimized incremental Greedy",
        "inc_dual_local": "Optimized dual-search + local",
        "greedy_insertion_no_relocate": "Greedy insertion without relocate",
        "greedy_insertion_due_only": "Greedy insertion with due-date order only",
        "greedy_insertion_random_only": "Greedy insertion with random order only",
        "greedy_insertion": "Greedy insertion",
        "greedy_insertion_random_shortlist": "Greedy insertion with random shortlist",
        "tabu_insertion": "Tabu Search insertion",
        "tabu_insertion_random_shortlist": "Tabu Search with random shortlist",
        "ga_insertion": "Genetic algorithm insertion",
        "ppo_append": "PPO append after fixed old schedule",
        "frontier2": "Optimized Frontier-2",
        "inc_multistart_beam3_local": "Multistart Beam-3 + local",
        "inc_multistart_beam5_local": "Multistart Beam-5 + local",
        "inc_multistart_diverse_beam2_local": "Multistart diverse Beam-2 + local",
        "inc_multistart_tdaware_local": "Multistart TD-aware + local",
        "inc_multistart_order_local": "Multistart order portfolio + local",
        "inc_multistart_oldtd_local": "Multistart old-TD-aware + local",
        "full_ppo_reference": "Reference PPO",
        "full_ppo": "Reference PPO",
        "full_ppo_stability": "Stability PPO",
    }
    fixed_method_order = [
        "inc_all",
        "inc_dual_local",
        "greedy_insertion_no_relocate",
        "greedy_insertion_due_only",
        "greedy_insertion_random_only",
        "greedy_insertion",
        "greedy_insertion_random_shortlist",
        "tabu_insertion",
        "tabu_insertion_random_shortlist",
        "ga_insertion",
        "ppo_append",
        "frontier2",
        "inc_multistart_beam3_local",
        "inc_multistart_beam5_local",
        "inc_multistart_diverse_beam2_local",
        "inc_multistart_tdaware_local",
        "inc_multistart_order_local",
        "inc_multistart_oldtd_local",
    ]
    fixed_methods = [method for method in fixed_method_order if method in available_methods]
    if getattr(args, "due_mode", "legacy_k") == "mk_work":
        scope_k = f"alpha Uniform({args.due_alpha_low}, {args.due_alpha_high})"
    elif getattr(args, "random_cases", False):
        scope_k = (
            f"urgent Uniform({args.urgent_k_low}, {args.urgent_k_high}) and "
            f"normal Uniform({args.normal_k_low}, {args.normal_k_high})"
        )
    else:
        scope_k = f"{args.k_values}"
    if getattr(args, "due_mode", "legacy_k") == "mk_work":
        due_description = (
            "- In `mk_work` mode, each case uses one shared `alpha`; "
            "new-job due dates are `due = alpha * initial_MK`."
        )
    else:
        due_description = "- In `legacy_k` mode, new-job due dates are `due = t_cut + k * total_work`."
    lines = [
        "# Urgent Job Insertion Benchmark Report",
        "",
        "## Scope",
        "",
        f"- Cases: `{case_count}`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.",
        f"- Initial jobs: `{args.init_jobs}`; inserted jobs: `{args.new_jobs}`; due sampling: `{scope_k}`.",
        "- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.",
        "- Initial-job due dates use `range3_tight`.",
        due_description,
        "- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.",
        "- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.",
        "- Gantt charts are generated only for seed 1; new-job operations are drawn with black borders.",
        "- Start abs diff sum is computed over old operations as sum(abs(after_start - original_start)); new operations are excluded.",
        "",
        "## Compared Methods",
        "",
    ]
    descriptions = {
        "inc_all": "Incremental all-position insertion; prioritizes response time.",
        "inc_dual_local": "Dual incremental search followed by restricted local relocation.",
        "greedy_insertion_no_relocate": "Analysis-only greedy insertion: the multi-start incremental construction without post-construction relocation.",
        "greedy_insertion_due_only": "Analysis-only greedy insertion: one incremental construction using ascending new-job due dates only; job id breaks equal due dates.",
        "greedy_insertion_random_only": "Analysis-only greedy insertion: one incremental construction using one seeded random new-job order.",
        "greedy_insertion": "Official fixed-backbone greedy insertion method: one incremental construction ordered by ascending due date only, without post-construction relocation.",
        "greedy_insertion_random_shortlist": "Analysis-only greedy insertion: the same construction and relocation order as Greedy insertion, but relocate samples a seeded uniform shortlist of legal positions instead of ranking by finish and delay.",
        "tabu_insertion": "Fixed-backbone Tabu Search initialized by greedy insertion. Each move relocates one new OP to a legal machine queue position; candidate positions use seeded uniform sampling, tabu reverse moves are temporarily blocked, and aspiration allows new global-best solutions. Fitness is fixed at 0.5 MK + 0.5 TD.",
        "tabu_insertion_random_shortlist": "Explicit alias for the official random-shortlist fixed-backbone Tabu Search.",
        "ga_insertion": "Fixed-backbone GA with fixed new-operation machine/gap/priority genes. Uniformly random topological interleaving of the old DAG and new job chains constructs feasible initial individuals without greedy seeding or objective optimization. Offspring undergo gap-sort repair and cycle checks, then deterministic cycle-edge repair across machine edges, bounded mutation retries, and designated-parent fallback. Duplicates are counted, not endlessly resampled; generations are fixed without early stopping.",
        "ppo_append": "Reference PPO schedules only new jobs after the fixed tail of every old machine queue.",
        "frontier2": "Frontier beam search with width two.",
        "inc_multistart_beam3_local": "Copy of insertion using construction Beam-3, followed by restricted local relocation.",
        "inc_multistart_beam5_local": "Copy of insertion using construction Beam-5, followed by restricted local relocation.",
        "inc_multistart_diverse_beam2_local": "Copy of insertion using a construction Beam-2 whose second state has a distinct new-OP machine/queue-anchor structure.",
        "inc_multistart_tdaware_local": "Copy of insertion with the time shortlist unioned with exact total-TD-ranked candidates.",
        "inc_multistart_order_local": "Copy of insertion with ten deterministic and four seeded-random job-order candidates.",
        "inc_multistart_oldtd_local": "Copy of insertion with at most six time-proxy positions plus six positions having the smallest exact old-job TD increase.",
        "full_ppo_reference": "Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.",
        "full_ppo": "Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.",
        "full_ppo_stability": "Stability PPO fully reschedules the time-zero problem with stability pair state enabled; it is not fixed-backbone.",
    }
    for method in [*fixed_methods, reference_method, *( [stability_method] if stability_method else [])]:
        if method in available_methods:
            lines.append(f"- `{method}` ({method_labels.get(method, method)}): {descriptions.get(method, 'Compared method.')}")
    lines += [
        "",
        "## Aggregate Results",
        "",
         "| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in method_summary:
        lines.append(
            f"| {row['method']} | {float(row['feasible_rate']):.3f} | {float(row['runtime_ms_mean']):.2f}/{float(row['runtime_ms_std']):.2f} | "
            f"{float(row['mk_after_mean']):.2f}/{float(row['mk_after_std']):.2f} | "
            f"{float(row['td_old_before_mean']):.2f}/{float(row['td_old_before_std']):.2f} | "
            f"{float(row['td_old_after_mean']):.2f}/{float(row['td_old_after_std']):.2f} | "
            f"{float(row['td_new_after_mean']):.2f}/{float(row['td_new_after_std']):.2f} | "
            f"{float(row['td_total_after_mean']):.2f}/{float(row['td_total_after_std']):.2f} | "
            f"{float(row['old_start_shift_abs_sum_mean']):.2f}/{float(row['old_start_shift_abs_sum_std']):.2f} | "
            f"{float(row['old_flip_mean']):.2f}/{float(row['old_flip_std']):.2f} | "
            f"{float(row['old_mchg_mean']):.2f}/{float(row['old_mchg_std']):.2f} |"
        )
    case_rows: dict[str, dict[str, Any]] = {}
    for row in summary:
        case_rows.setdefault(str(row["case_id"]), row)
    winner_td: dict[str, int] = defaultdict(int)
    winner_mk: dict[str, int] = defaultdict(int)
    for case_id in sorted(case_rows):
        candidates = [
            row for row in summary
            if row["case_id"] == case_id and int(row["feasible"]) and row["method"] in fixed_methods
        ]
        if candidates:
            winner_td[min(candidates, key=lambda row: float(row["td_total_after"]))["method"]] += 1
            winner_mk[min(candidates, key=lambda row: float(row["mk_after"]))["method"]] += 1
    lines += [
        "",
        "## Fixed-Backbone Method Wins",
        "",
        f"The counts below compare only the {len(fixed_methods)} fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.",
        "",
        "| Method | Total TD wins | MK wins |",
        "|---|---:|---:|",
    ]
    for method in fixed_methods:
        lines.append(f"| {method} | {winner_td.get(method, 0)} | {winner_mk.get(method, 0)} |")
    grouped_by_new: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    grouped_columns = [
        (method, method_labels.get(method, method))
        for method in [*fixed_methods, reference_method, *( [stability_method] if stability_method else [])]
        if method in available_methods
    ]
    grouped_methods = {method for method, _ in grouped_columns}
    for row in summary:
        if int(row["feasible"]) and row["method"] in grouped_methods:
            grouped_by_new[int(row["new_jobs"])][str(row["method"])].append(float(row["td_total_after"]))
    lines += [
        "",
        "## Total TD by New-Job Count",
        "",
        "| New jobs | " + " | ".join(label for _, label in grouped_columns) + " |",
        "|---:|" + "---:|" * len(grouped_columns),
    ]
    for new_jobs in sorted(grouped_by_new):
        values = grouped_by_new[new_jobs]
        cells = []
        for method, _ in grouped_columns:
            mean, std = _mean_std(values.get(method, []))
            cells.append(f"{mean:.2f} +/- {std:.2f}")
        lines.append(f"| {new_jobs} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Comparison by New-Job Count",
        "",
        "Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.",
        "",
        "| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in new_job_summary:
        lines.append(
            f"| {int(row['new_jobs'])} | {method_labels.get(str(row['method']), str(row['method']))} | "
            f"{int(row['cases'])} | {float(row['feasible_rate']):.3f} | "
            f"{float(row['mk_mean']):.2f}/{float(row['mk_std']):.2f} | "
            f"{float(row['td_total_mean']):.2f}/{float(row['td_total_std']):.2f} | "
            f"{float(row['runtime_ms_mean']):.2f}/{float(row['runtime_ms_std']):.2f} | "
            f"{float(row['start_abs_sum_mean']):.2f}/{float(row['start_abs_sum_std']):.2f} | "
            f"{float(row['flip_mean']):.2f}/{float(row['flip_std']):.2f} | "
            f"{float(row['machine_change_mean']):.2f}/{float(row['machine_change_std']):.2f} |"
        )
    due_grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in summary:
        if int(row["feasible"]):
            due_grouped[(str(row.get("due_group", "unknown") or "unknown"), str(row["method"]))].append(row)
    lines += [
        "",
        "## Results by Due Group",
        "",
        "Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.",
        "",
        "| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (due_group, method), items in sorted(due_grouped.items()):
        lines.append(
            f"| {due_group} | {method_labels.get(method, method)} | {len(items)} | "
            f"{_mean_std([float(item['runtime_ms']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['mk_after']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['td_old_before']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['td_old_after']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['td_total_after']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['old_flip_count']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['old_machine_change_count']) for item in items])[0]:.2f} |"
        )
    summary_by_method = {str(row["method"]): row for row in method_summary}
    fixed_summary = [summary_by_method[method] for method in fixed_methods]
    best_fixed_td = min(fixed_summary, key=lambda row: float(row["td_total_after_mean"]), default=None)
    best_fixed_mk = min(fixed_summary, key=lambda row: float(row["mk_after_mean"]), default=None)
    fastest_fixed = min(fixed_summary, key=lambda row: float(row["runtime_ms_mean"]), default=None)
    reference_ppo_row = summary_by_method.get(reference_method)
    stability_ppo_row = summary_by_method[stability_method] if stability_method is not None else None
    comparison_notes: list[str] = []
    feasible_rows = [row for row in summary if int(row["feasible"])]
    if feasible_rows and fixed_summary:
        best_td = min(feasible_rows, key=lambda row: float(row["td_total_after"]))
        best_mk = min(feasible_rows, key=lambda row: float(row["mk_after"]))
        if reference_ppo_row is None:
            reference_note = "Reference PPO was not included in this run."
        else:
            reference_note = (
                f"`{reference_method}` has mean old flips `{float(reference_ppo_row['old_flip_mean']):.2f}` "
                f"and old machine changes `{float(reference_ppo_row['old_mchg_mean']):.2f}`."
            )
        lines += [
            "",
            "## Interpretation",
            "",
            f"- Best single feasible case by total TD: `{best_td['method']}` on `{best_td['case_id']}` (`{float(best_td['td_total_after']):.2f}`). This is not an aggregate winner; use `method_summary.csv` for means/std.",
            f"- Best single feasible case by makespan: `{best_mk['method']}` on `{best_mk['case_id']}` (`{float(best_mk['mk_after']):.2f}`).",
            f"- Among fixed-Backbone methods, `{best_fixed_td['method']}` has the lowest mean total TD (`{float(best_fixed_td['td_total_after_mean']):.2f}`), while `{best_fixed_mk['method']}` has the lowest mean MK (`{float(best_fixed_mk['mk_after_mean']):.2f}`).",
            f"- `{fastest_fixed['method']}` is the fastest fixed-Backbone method at `{float(fastest_fixed['runtime_ms_mean']):.2f}` ms mean. {reference_note}",
            "- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.",
            "- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.",
        ]
        lines.extend(comparison_notes)
        if stability_ppo_row is not None:
            lines.insert(
                len(lines) - 2,
                f"- `full_ppo_stability` has mean MK `{float(stability_ppo_row['mk_after_mean']):.2f}`, total TD `{float(stability_ppo_row['td_total_after_mean']):.2f}`, old flips `{float(stability_ppo_row['old_flip_mean']):.2f}`, and old machine changes `{float(stability_ppo_row['old_mchg_mean']):.2f}`; compare it with `{reference_method}` on the same cases.",
            )
    failed = [row for row in summary if not int(row["feasible"])]
    lines += [
        "",
        "## Reproducibility",
        "",
        f"- Reference model: `{reference_model_display}`; stability model: `{args.stability_model_path}`.",
        "- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.",
        f"- Output directory: `{output_dir.as_posix()}`.",
        f"- Failed rows: `{len(failed)}`; failures are retained instead of silently falling back to another method.",
        "",
        "## Files",
        "",
        "- `summary.csv`: one row per case and method.",
        "- `method_summary.csv`: mean/std across cases for each method.",
        "- `due_method_summary.csv`: method means separated into urgent and normal due groups.",
        "- `group_summary.csv`: grouped means by new-job count, k value, and method.",
        "- `new_job_summary.csv`: long-form means/std by new-job count for MK, TD, runtime, start-time shift, PPO flips, and machine changes.",
        "- `new_job_comparison.csv`: one wide comparison row for each new-job count.",
        "- `schedule_details.csv`: operation-level before/after schedule details.",
        "- `case_metadata.csv`: fixed case generation metadata.",
        "- `gantt/`: seed 1 only, one multi-panel Gantt chart per new-job count; new-job operations have black borders.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(_default_config_path()))
    parser.add_argument("--model-path", default="", help="Backward-compatible alias for --reference-model-path.")
    parser.add_argument("--reference-model-path", default="trained_weights/lower_level/referencePPO.pth")
    parser.add_argument("--stability-model-path", default="trained_weights/lower_level/stabilityPPO.pth")
    parser.add_argument("--output-dir", default="analysis_results/urgent_insertion_benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 31)))
    parser.add_argument("--init-jobs", nargs="+", type=int, default=[40])
    parser.add_argument("--new-jobs", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--k-values", nargs="+", type=float, default=[5.0, 1.0, 0.0, -0.5, -1.0, -1.5])
    parser.add_argument(
        "--due-mode",
        choices=("mk_work", "legacy_k"),
        default=None,
        help="New-job due-date mode. mk_work uses alpha*initial_MK; legacy_k keeps the old k*total_work mode.",
    )
    parser.add_argument("--due-alpha-low", type=float, default=-0.1)
    parser.add_argument("--due-alpha-high", type=float, default=1.5)
    parser.add_argument("--due-k-low", type=float, default=7.0, help="Retained for CLI compatibility; unused by mk_work.")
    parser.add_argument("--due-k-high", type=float, default=10.0, help="Retained for CLI compatibility; unused by mk_work.")
    parser.add_argument("--random-cases", action="store_true", help="Sample urgent/normal k per paired case.")
    parser.add_argument("--due-groups", nargs="+", default=["urgent", "normal"])
    parser.add_argument("--urgent-k-low", type=float, default=-1.0)
    parser.add_argument("--urgent-k-high", type=float, default=1.0)
    parser.add_argument("--normal-k-low", type=float, default=1.0)
    parser.add_argument("--normal-k-high", type=float, default=3.0)
    parser.add_argument("--mk-weight", type=float, default=0.5)
    parser.add_argument("--td-weight", type=float, default=0.5)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Default methods: greedy_insertion tabu_insertion ga_insertion full_ppo_reference. Analysis methods: greedy_insertion_no_relocate greedy_insertion_due_only greedy_insertion_random_only greedy_insertion_random_shortlist tabu_insertion_random_shortlist. Legacy alias: insertion = greedy_insertion.",
    )
    parser.add_argument("--tabu-iterations", type=int, default=100)
    parser.add_argument("--tabu-tenure", type=int, default=10)
    parser.add_argument("--tabu-max-candidate-moves", type=int, default=150)
    parser.add_argument("--tabu-op-sample", type=int, default=20)
    parser.add_argument("--tabu-position-cap", type=int, default=8)
    parser.add_argument("--skip-gantt", action="store_true", help="Do not render seed-1 Gantt charts.")
    parser.add_argument("--ga-population-size", type=int, default=50)
    parser.add_argument("--ga-generations", type=int, default=100)
    parser.add_argument("--ga-crossover-rate", type=float, default=0.8)
    parser.add_argument("--ga-repair-attempts", type=int, default=30)
    parser.add_argument("--ga-elite-count", type=int, default=2)
    parser.add_argument("--report-only", default="", help="Regenerate report/aggregates from an existing benchmark run directory.")
    return parser


def _validate_run_args(args: argparse.Namespace) -> list[str]:
    methods = list(dict.fromkeys(_canonical_method(method) for method in (args.methods or DEFAULT_METHODS)))
    unknown = [method for method in methods if method not in KNOWN_METHODS]
    if unknown:
        raise ValueError(f"Unknown benchmark method(s): {unknown}")
    if args.ga_population_size < 2:
        raise ValueError("--ga-population-size must be at least 2.")
    if args.ga_generations < 1 or args.ga_repair_attempts < 0:
        raise ValueError("--ga-generations must be positive; --ga-repair-attempts must be nonnegative.")
    if not 1 <= args.ga_elite_count < args.ga_population_size:
        raise ValueError("--ga-elite-count must be at least 1 and less than population size.")
    if not 0.0 <= args.ga_crossover_rate <= 1.0:
        raise ValueError("--ga-crossover-rate must be finite and between 0 and 1.")
    if any(
        value < 0
        for value in (
            args.tabu_iterations,
            args.tabu_tenure,
            args.tabu_max_candidate_moves,
            args.tabu_op_sample,
            args.tabu_position_cap,
        )
    ):
        raise ValueError("Tabu Search limits must be nonnegative.")
    if any(not math.isfinite(value) or value < 0 for value in (args.mk_weight, args.td_weight)) or args.mk_weight + args.td_weight <= 0:
        raise ValueError("Objective weights must be finite, nonnegative, and have a positive sum.")
    return methods


def main() -> None:
    args = _parser().parse_args(ORIGINAL_ARGV[1:])
    if args.due_mode is None:
        # Preserve the historical --random-cases behavior while making the
        # new MK-only mode the default for ordinary runs.
        args.due_mode = "legacy_k" if args.random_cases else "mk_work"
    if args.report_only:
        run_dir = Path(args.report_only)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        summary_path = run_dir / "summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Existing benchmark summary not found: {summary_path}")
        with summary_path.open(encoding="utf-8-sig", newline="") as handle:
            summary_rows = [
                {**row, "method": _canonical_method(row.get("method", ""))}
                for row in csv.DictReader(handle)
            ]
        method_summary = _write_method_summary(run_dir / "method_summary.csv", summary_rows)
        _write_group_summary(run_dir / "group_summary.csv", summary_rows)
        new_job_summary = _write_new_job_summary(run_dir / "new_job_summary.csv", summary_rows)
        _write_new_job_comparison(run_dir / "new_job_comparison.csv", summary_rows)
        _write_due_method_summary(run_dir / "due_method_summary.csv", summary_rows)
        _write_due_newjob_comparison(run_dir / "due_newjob_comparison.csv", summary_rows)
        _write_top_ppo_insertion_gap(run_dir / "top5_ppo_insertion_td_gap.csv", summary_rows)
        _write_report(
            run_dir / "report.md",
            args,
            summary_rows,
            method_summary,
            new_job_summary,
            len({row["case_id"] for row in summary_rows}),
            run_dir,
        )
        print(f"[DONE] report={run_dir / 'report.md'}")
        print(f"[DONE] group_summary={run_dir / 'group_summary.csv'}")
        return
    methods = _validate_run_args(args)
    reference_path = Path(args.model_path or args.reference_model_path)
    if not reference_path.is_absolute():
        reference_path = ROOT / reference_path
    stability_path = Path(args.stability_model_path)
    if not stability_path.is_absolute():
        stability_path = ROOT / stability_path
    for checkpoint in (reference_path,):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Lower PPO checkpoint not found: {checkpoint}")
    if args.due_mode == "mk_work":
        if float(args.due_alpha_low) >= float(args.due_alpha_high):
            raise ValueError("Due alpha bounds must satisfy low < high.")
        if float(args.due_k_low) >= float(args.due_k_high):
            raise ValueError("Due K bounds must satisfy low < high.")
    elif args.random_cases:
        if float(args.urgent_k_low) >= float(args.urgent_k_high):
            raise ValueError("Urgent k bounds must satisfy low < high.")
        if float(args.normal_k_low) >= float(args.normal_k_high):
            raise ValueError("Normal k bounds must satisfy low < high.")

    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    run_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    gantt_dir = run_dir / "gantt"
    gantt_dir.mkdir()

    print(f"[INIT] config={args.config}")
    print(f"[INIT] reference_model={reference_path}")
    print(f"[INIT] stability_model={stability_path}")
    if args.due_mode == "mk_work":
        case_count = len(args.seeds) * len(args.init_jobs) * len(args.new_jobs)
    elif args.random_cases:
        case_count = len(args.seeds) * len(args.init_jobs) * len(args.new_jobs) * len(args.due_groups)
    else:
        case_count = len(args.seeds) * len(args.init_jobs) * len(args.new_jobs) * len(args.k_values)
    print(f"[INIT] cases={case_count}")
    reference_ppo = _load_policy(reference_path, stability_enabled=False)
    stability_ppo = None  # Historical dispatch below is not enabled by the current CLI.
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    case_count = 0
    for seed in args.seeds:
        for init_jobs in args.init_jobs:
            print(f"[BASE] seed={seed} init_jobs={init_jobs}")
            base_template = _initial_case(
                reference_ppo,
                int(seed),
                int(init_jobs),
            )
            groups = {new_jobs: _new_group(int(seed), int(init_jobs), int(new_jobs)) for new_jobs in args.new_jobs}
            for new_jobs, group in groups.items():
                if args.due_mode == "mk_work":
                    due_rng = np.random.default_rng(
                        int(seed) * 2_000_003
                        + int(init_jobs) * 20_011
                        + int(new_jobs) * 211
                        + 53
                    )
                    alpha = float(due_rng.uniform(args.due_alpha_low, args.due_alpha_high))
                    k_value = 0.0
                    case_specs = [("mk_work", k_value, alpha)]
                elif args.random_cases:
                    case_specs = []
                    for due_group in args.due_groups:
                        due_group = str(due_group).lower()
                        if due_group == "urgent":
                            low, high = float(args.urgent_k_low), float(args.urgent_k_high)
                        elif due_group == "normal":
                            low, high = float(args.normal_k_low), float(args.normal_k_high)
                        else:
                            raise ValueError(f"Unsupported due group: {due_group}")
                        k_rng = np.random.default_rng(
                            int(seed) * 2_000_003
                            + int(init_jobs) * 20_011
                            + int(new_jobs) * 211
                            + (17 if due_group == "urgent" else 31)
                        )
                        case_specs.append((due_group, float(k_rng.uniform(low, high)), None))
                else:
                    case_specs = [("", float(k_value), None) for k_value in args.k_values]
                for due_group, k_value, alpha in case_specs:
                    case_count += 1
                    base = base_template
                    due_by_job, due_mk_component, due_work_by_job = _new_due_schedule(
                        base,
                        group,
                        float(k_value),
                        alpha,
                    )
                    case_id = _case_id(seed, init_jobs, new_jobs, k_value, due_group, alpha)
                    print(f"[CASE {case_count}] {case_id} arrival_time=0.00")
                    metadata_rows.append(
                        {
                            "case_id": case_id,
                            "seed": seed,
                            "init_jobs": init_jobs,
                            "new_jobs": new_jobs,
                            "due_group": due_group,
                            "k": k_value,
                            "due_alpha": "" if alpha is None else alpha,
                            "due_mk_component": due_mk_component,
                            "tcut_ratio": 0.0,
                            "t_cut": base.t_cut,
                            "arrival_time_min": base.t_cut,
                            "arrival_time_max": base.t_cut,
                            "initial_mk": base.initial_mk,
                            "initial_td": base.initial_td,
                            "initial_due_min": float(np.min(base.due_dates)),
                            "initial_due_mean": float(np.mean(base.due_dates)),
                            "initial_due_max": float(np.max(base.due_dates)),
                            "new_work_min": float(min(group.work_by_job.values())),
                            "new_work_mean": float(np.mean(list(group.work_by_job.values()))),
                            "new_work_max": float(max(group.work_by_job.values())),
                            "due_work_min": float(min(due_work_by_job.values())),
                            "due_work_mean": float(np.mean(list(due_work_by_job.values()))),
                            "due_work_max": float(max(due_work_by_job.values())),
                            "new_due_rel_min": float(min(value - base.t_cut for value in due_by_job.values())),
                            "new_due_rel_mean": float(np.mean([value - base.t_cut for value in due_by_job.values()])),
                            "new_due_rel_max": float(max(value - base.t_cut for value in due_by_job.values())),
                        }
                    )
                    case_rows: dict[str, list[dict[str, Any]]] = {"before": [dict(row) for row in base.initial_rows]}
                    for method in methods:
                        if method == "full_ppo_reference":
                            outcome = _full_ppo_outcome(
                                reference_ppo,
                                base,
                                group,
                                due_by_job,
                                args.mk_weight,
                                args.td_weight,
                                method_name=method,
                                stability_enabled=False,
                            )
                        elif method == "ppo_append":
                            outcome = _ppo_append_outcome(
                                reference_ppo,
                                base,
                                group,
                                due_by_job,
                                args.mk_weight,
                                args.td_weight,
                            )
                        elif method == "full_ppo_stability":
                            outcome = _full_ppo_outcome(
                                stability_ppo,
                                base,
                                group,
                                due_by_job,
                                args.mk_weight,
                                args.td_weight,
                                method_name=method,
                                stability_enabled=True,
                            )
                        else:
                            state = _make_state(base, group, due_by_job)
                            outcome = _heuristic_outcome(method, state, args, int(seed) + int(init_jobs) + int(new_jobs))
                        summary_rows.append(
                            _summary_row(
                                base,
                                group,
                                float(k_value),
                                alpha,
                                due_mk_component,
                                due_work_by_job,
                                due_by_job,
                                outcome,
                                args.mk_weight,
                                args.td_weight,
                                due_group=due_group,
                            )
                        )
                        case_rows[method] = outcome.rows
                        detail_rows.extend(_detail_rows(base, case_id, method, "after", outcome.rows))
                    detail_rows.extend(_detail_rows(base, case_id, "initial", "before", base.initial_rows))
                    if int(seed) == 1 and not args.skip_gantt:
                        _plot_case(gantt_dir / f"{case_id}.png", base, case_id, case_rows)

    summary_fields = [
        "case_id", "seed", "init_jobs", "new_jobs", "due_group", "k", "due_alpha", "due_mk_component",
        "due_work_min", "due_work_mean", "due_work_max", "new_due_min", "new_due_mean", "new_due_max",
        "tcut_ratio", "t_cut", "arrival_time_min", "arrival_time_max",
        "method", "feasible", "runtime_ms", "mk_before", "td_old_before", "mk_after", "td_old_after",
        "td_new_after", "td_total_after", "delta_mk", "delta_td_old", "delta_td_total", "old_flip_count",
        "old_machine_change_count", "old_start_shift_abs_sum", "old_start_shift_mean", "old_start_shift_max", "old_start_shift_q75",
        "objective_after", "notes",
    ]
    metadata_fields = list(metadata_rows[0].keys()) if metadata_rows else []
    detail_fields = [
        "case_id", "seed", "init_jobs", "method", "view", "job_id", "op_idx", "machine", "start", "end",
        "duration", "due", "phase", "is_old", "locked",
    ]
    _write_csv(run_dir / "summary.csv", summary_rows, summary_fields)
    _write_csv(run_dir / "schedule_details.csv", detail_rows, detail_fields)
    _write_csv(run_dir / "case_metadata.csv", metadata_rows, metadata_fields)
    method_summary = _write_method_summary(run_dir / "method_summary.csv", summary_rows)
    _write_group_summary(run_dir / "group_summary.csv", summary_rows)
    new_job_summary = _write_new_job_summary(run_dir / "new_job_summary.csv", summary_rows)
    _write_new_job_comparison(run_dir / "new_job_comparison.csv", summary_rows)
    _write_due_method_summary(run_dir / "due_method_summary.csv", summary_rows)
    _write_due_newjob_comparison(run_dir / "due_newjob_comparison.csv", summary_rows)
    _write_top_ppo_insertion_gap(run_dir / "top5_ppo_insertion_td_gap.csv", summary_rows)
    _write_report(run_dir / "report.md", args, summary_rows, method_summary, new_job_summary, case_count, run_dir)
    print(f"[DONE] output={run_dir}")
    print(f"[DONE] summary={run_dir / 'summary.csv'}")
    print(f"[DONE] report={run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
