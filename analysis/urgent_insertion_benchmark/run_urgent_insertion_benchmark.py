"""Benchmark urgent-job insertion while preserving an old schedule backbone.

The benchmark is intentionally independent from the dynamic HRL environment.
It generates one fixed old PPO schedule, cuts it at the latest arrival time,
and compares insertion heuristics against a full lower-level PPO reschedule.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import os
import random
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_ARGV = list(sys.argv)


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


def _initial_case(ppo, seed: int, init_jobs: int, tcut_fraction: float) -> BaseCase:
    configs.n_j = int(init_jobs)
    job_lengths, op_pt, _ = SD2_instance_generator(configs, seed=int(seed), mode="uniform")
    due_dates = generate_due_dates(
        job_lengths,
        op_pt,
        due_date_mode="range3_mixed",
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
    t_cut = float(initial_mk * float(tcut_fraction))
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


def _make_state(base: BaseCase, group: NewGroup, k_value: float) -> ScheduleState:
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
        due = float(base.t_cut + k_value * group.work_by_job[jid])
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


def _insert_candidates(
    state: ScheduleState,
    key: Key,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> list[tuple[ScheduleState, Evaluation, int, int]]:
    result = []
    for machine, position in _candidate_positions(state, key, position_cap):
        child = state.clone()
        child.insert_new_op(key, machine, position)
        evaluation = _evaluate(child, mk_weight, td_weight)
        if evaluation.feasible:
            result.append((child, evaluation, machine, position))
    return result


def _state_signature(state: ScheduleState) -> tuple:
    return tuple(tuple(key for key in sequence if key in state.new_keys) for sequence in state.machine_sequences)


def _expand_job(
    state: ScheduleState,
    job_id: int,
    beam_width: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> list[tuple[ScheduleState, Evaluation]]:
    partial: list[tuple[ScheduleState, Evaluation]] = [
        (state, _evaluate(state, mk_weight, td_weight))
    ]
    keys = list(state.job_sequences[int(job_id)])
    for key in keys:
        expanded: list[tuple[ScheduleState, Evaluation]] = []
        for partial_state, _ in partial:
            for child, evaluation, _, _ in _insert_candidates(
                partial_state, key, position_cap, mk_weight, td_weight
            ):
                expanded.append((child, evaluation))
        expanded.sort(key=lambda item: (item[1].objective, item[1].mk, item[1].td_total))
        unique: list[tuple[ScheduleState, Evaluation]] = []
        seen = set()
        for item in expanded:
            signature = _state_signature(item[0])
            if signature in seen:
                continue
            seen.add(signature)
            unique.append(item)
            if len(unique) >= max(1, int(beam_width)):
                break
        partial = unique
        if not partial:
            break
    return partial


def _job_priority(state: ScheduleState, jid: int) -> tuple[float, float, int]:
    first = state.ops[state.job_sequences[jid][0]]
    work = sum(float(np.mean(op.pt_by_machine[op.pt_by_machine > 0])) for op in (state.ops[key] for key in state.job_sequences[jid]))
    return (float(first.due), -work, int(jid))


def _first_op_options(
    state: ScheduleState,
    jid: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> list[tuple[ScheduleState, Evaluation]]:
    key = state.job_sequences[jid][0]
    options = [
        (child, evaluation)
        for child, evaluation, _, _ in _insert_candidates(
            state, key, position_cap, mk_weight, td_weight
        )
    ]
    options.sort(key=lambda item: (item[1].objective, item[1].mk, item[1].td_total))
    return options


def _choose_regret_job(
    state: ScheduleState,
    remaining: list[int],
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> Optional[int]:
    scored = []
    for jid in remaining:
        options = _first_op_options(state, jid, position_cap, mk_weight, td_weight)
        if not options:
            continue
        best = float(options[0][1].objective)
        second = float(options[1][1].objective) if len(options) > 1 else best + abs(best) + 1.0
        regret = second - best
        scored.append((regret, -best, _job_priority(state, jid), int(jid)))
    if not scored:
        return None
    scored.sort(reverse=True)
    return int(scored[0][3])


def _build_regret(
    state: ScheduleState,
    job_ids: list[int],
    beam_width: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    remaining = list(job_ids)
    beams: list[tuple[ScheduleState, Evaluation]] = [(state, _evaluate(state, mk_weight, td_weight))]
    while remaining:
        probe_state = beams[0][0]
        selected = _choose_regret_job(probe_state, remaining, position_cap, mk_weight, td_weight)
        if selected is None:
            return None
        expanded: list[tuple[ScheduleState, Evaluation]] = []
        for beam_state, _ in beams:
            expanded.extend(
                _expand_job(
                    beam_state,
                    selected,
                    beam_width,
                    position_cap,
                    mk_weight,
                    td_weight,
                )
            )
        if not expanded:
            return None
        expanded.sort(key=lambda item: (item[1].objective, item[1].mk, item[1].td_total))
        unique = []
        seen = set()
        for item in expanded:
            sig = _state_signature(item[0])
            if sig in seen:
                continue
            seen.add(sig)
            unique.append(item)
            if len(unique) >= max(1, int(beam_width)):
                break
        beams = unique
        remaining.remove(selected)
    return beams[0] if beams else None


def _build_sequential_jobs(
    state: ScheduleState,
    job_ids: list[int],
    beam_width: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    """Insert jobs in fixed due/work priority, optionally retaining a small beam."""
    beams: list[tuple[ScheduleState, Evaluation]] = [(state, _evaluate(state, mk_weight, td_weight))]
    ordered_jobs = sorted(job_ids, key=lambda jid: _job_priority(state, jid))
    for jid in ordered_jobs:
        expanded: list[tuple[ScheduleState, Evaluation]] = []
        for beam_state, _ in beams:
            expanded.extend(
                _expand_job(
                    beam_state,
                    jid,
                    max(1, int(beam_width)),
                    position_cap,
                    mk_weight,
                    td_weight,
                )
            )
        if not expanded:
            return None
        expanded.sort(key=lambda item: (item[1].objective, item[1].mk, item[1].td_total))
        unique: list[tuple[ScheduleState, Evaluation]] = []
        seen = set()
        for item in expanded:
            signature = _state_signature(item[0])
            if signature in seen:
                continue
            seen.add(signature)
            unique.append(item)
            if len(unique) >= max(1, int(beam_width)):
                break
        beams = unique
    return beams[0] if beams else None


def _build_greedy(
    state: ScheduleState,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    return _build_sequential_jobs(
        state,
        state.new_job_ids,
        1,
        position_cap,
        mk_weight,
        td_weight,
    )


def _build_greedy_beam(
    state: ScheduleState,
    beam_width: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    return _build_sequential_jobs(
        state,
        state.new_job_ids,
        beam_width,
        position_cap,
        mk_weight,
        td_weight,
    )


def _build_alns(
    initial: tuple[ScheduleState, Evaluation],
    beam_width: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
    iterations: int,
    time_limit_s: float,
    rng_seed: int,
    repair_mode: str = "regret",
) -> tuple[ScheduleState, Evaluation]:
    best_state, best_eval = initial
    rng = random.Random(int(rng_seed))
    start_time = time.perf_counter()
    if len(best_state.new_job_ids) <= 1:
        return best_state, best_eval
    for _ in range(max(0, int(iterations))):
        if time.perf_counter() - start_time >= float(time_limit_s):
            break
        count = rng.randint(1, min(3, len(best_state.new_job_ids)))
        removed = rng.sample(best_state.new_job_ids, count)
        partial = best_state.remove_new_jobs(removed)
        if repair_mode == "greedy":
            repaired = _build_sequential_jobs(
                partial,
                removed,
                max(1, int(beam_width)),
                position_cap,
                mk_weight,
                td_weight,
            )
        else:
            repaired = _build_regret(
                partial,
                removed,
                max(1, int(beam_width)),
                position_cap,
                mk_weight,
                td_weight,
            )
        if repaired is None:
            continue
        candidate_state, candidate_eval = repaired
        if candidate_eval.objective + 1e-8 < best_eval.objective:
            best_state, best_eval = candidate_state, candidate_eval
    return best_state, best_eval


def _paper_transition(
    parent: ScheduleState,
    child: ScheduleState,
    evaluation_parent: Evaluation,
    evaluation_child: Evaluation,
    key: Key,
    mk_weight: float,
    td_weight: float,
) -> tuple[float, float, float, float]:
    del mk_weight, td_weight
    op = child.ops[key]
    b = float(evaluation_child.end[key])
    g = float(evaluation_child.mk - evaluation_parent.mk)
    remaining_work = 0.0
    sequence = child.job_sequences[op.job_id]
    after = False
    for future_key in sequence:
        if future_key == key:
            after = True
            continue
        if not after or future_key not in child.active_keys:
            continue
        values = child.ops[future_key].pt_by_machine
        feasible = values[values > 0]
        if feasible.size:
            remaining_work += float(np.min(feasible))
    h = float(evaluation_parent.mk - b)
    penalty = max(0.0, remaining_work - h)
    f = g + penalty
    return g, h, penalty, f


def _pareto_filter(records: list[tuple[ScheduleState, Evaluation, float, float, float, float]]) -> list[tuple[ScheduleState, Evaluation, float, float, float, float]]:
    result = []
    for index, record in enumerate(records):
        _, _, g, h, _, _ = record
        dominated = False
        for other_index, other in enumerate(records):
            if index == other_index:
                continue
            _, _, other_g, other_h, _, _ = other
            if other_g <= g and other_h >= h and (other_g < g or other_h > h):
                dominated = True
                break
        if not dominated:
            result.append(record)
    return result


def _paper_insert_job(
    start_state: ScheduleState,
    job_id: int,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
    max_expansions: int,
    candidate_limit: int,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    counter = 0
    initial_eval = _evaluate(start_state, mk_weight, td_weight)
    open_nodes: list[tuple[float, int, int, ScheduleState, Evaluation]] = [(0.0, counter, 0, start_state, initial_eval)]
    counter += 1
    keys = list(start_state.job_sequences[job_id])
    expansions = 0
    while open_nodes and expansions < max(1, int(max_expansions)):
        _, _, op_index, state, parent_eval = heapq.heappop(open_nodes)
        if op_index >= len(keys):
            return state, parent_eval
        key = keys[op_index]
        records = []
        for child, evaluation, _, _ in _insert_candidates(
            state, key, position_cap, mk_weight, td_weight
        ):
            g, h, penalty, f = _paper_transition(
                state, child, parent_eval, evaluation, key, mk_weight, td_weight
            )
            records.append((child, evaluation, g, h, penalty, f))
        records = _pareto_filter(records)
        records.sort(key=lambda record: (record[5], record[2], -record[3]))
        for child, evaluation, _, _, _, f in records[: max(1, int(candidate_limit))]:
            heapq.heappush(open_nodes, (float(f), counter, op_index + 1, child, evaluation))
            counter += 1
        expansions += 1
    return None


def _build_paper(
    state: ScheduleState,
    position_cap: int,
    mk_weight: float,
    td_weight: float,
    max_expansions: int,
    candidate_limit: int,
) -> Optional[tuple[ScheduleState, Evaluation]]:
    current = state
    job_ids = sorted(state.new_job_ids, key=lambda jid: _job_priority(state, jid))
    for jid in job_ids:
        result = _paper_insert_job(
            current,
            jid,
            position_cap,
            mk_weight,
            td_weight,
            max_expansions,
            candidate_limit,
        )
        if result is None:
            return None
        current = result[0]
    return current, _evaluate(current, mk_weight, td_weight)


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
        "old_start_shift_mean": float(np.mean(shifts)),
        "old_start_shift_max": float(np.max(shifts)),
        "old_start_shift_q75": float(np.quantile(shifts, 0.75)),
    }


def _subproblem_for_full_ppo(base: BaseCase, group: NewGroup, k_value: float):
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
        sub_due.append(float(k_value * group.work_by_job[jid]))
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
    k_value: float,
    mk_weight: float,
    td_weight: float,
    method_name: str,
    stability_enabled: bool,
) -> Outcome:
    started = time.perf_counter()
    try:
        lengths, pt, due_rel, ready_rel, machine_free_rel, mapping = _subproblem_for_full_ppo(base, group, k_value)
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
                    due = float(base.t_cut + k_value * group.work_by_job[key[0]])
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


def _heuristic_outcome(
    method: str,
    state: ScheduleState,
    args: argparse.Namespace,
    seed: int,
) -> Outcome:
    started = time.perf_counter()
    result: Optional[tuple[ScheduleState, Evaluation]] = None
    notes = ""
    if method == "greedy":
        result = _build_greedy(state, args.position_cap, args.mk_weight, args.td_weight)
    elif method == "greedy_alns":
        initial = _build_greedy(state, args.position_cap, args.mk_weight, args.td_weight)
        if initial is not None:
            result = _build_alns(
                initial,
                1,
                args.position_cap,
                args.mk_weight,
                args.td_weight,
                args.alns_iterations,
                args.alns_time_limit,
                seed * 1009 + len(state.new_job_ids),
                repair_mode="greedy",
            )
    elif method == "greedy_beam3":
        result = _build_greedy_beam(state, 3, args.position_cap, args.mk_weight, args.td_weight)
    elif method == "greedy_beam3_alns":
        initial = _build_greedy_beam(state, 3, args.position_cap, args.mk_weight, args.td_weight)
        if initial is not None:
            result = _build_alns(
                initial,
                3,
                args.position_cap,
                args.mk_weight,
                args.td_weight,
                args.alns_iterations,
                args.alns_time_limit,
                seed * 1009 + len(state.new_job_ids),
                repair_mode="greedy",
            )
    elif method == "regret2":
        result = _build_regret(state, state.new_job_ids, 1, args.position_cap, args.mk_weight, args.td_weight)
    elif method == "regret2_beam5":
        result = _build_regret(
            state,
            state.new_job_ids,
            max(1, int(args.beam_width)),
            args.position_cap,
            args.mk_weight,
            args.td_weight,
        )
    elif method in {"regret2_alns", "regret2_beam5_alns"}:
        beam = 1 if method == "regret2_alns" else max(1, int(args.beam_width))
        initial = _build_regret(state, state.new_job_ids, beam, args.position_cap, args.mk_weight, args.td_weight)
        if initial is not None:
            result = _build_alns(
                initial,
                beam,
                args.position_cap,
                args.mk_weight,
                args.td_weight,
                args.alns_iterations,
                args.alns_time_limit,
                seed * 1009 + len(state.new_job_ids),
            )
    elif method == "paper_pareto_astar":
        result = _build_paper(
            state,
            args.position_cap,
            args.mk_weight,
            args.td_weight,
            args.paper_expansions,
            args.paper_candidate_limit,
        )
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
) -> str:
    k_label = f"p{str(k_value).replace('.', 'p')}" if k_value >= 0 else f"m{str(abs(k_value)).replace('.', 'p')}"
    suffix = f"_{due_group}" if due_group else ""
    return f"seed{int(seed):02d}_init{int(init_jobs)}_new{int(new_jobs)}{suffix}_k{k_label}"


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
    outcome: Outcome,
    mk_weight: float,
    td_weight: float,
    due_group: str = "",
) -> dict[str, Any]:
    case_id = _case_id(base.seed, base.init_jobs, group.new_jobs, k_value, due_group)
    row: dict[str, Any] = {
        "case_id": case_id,
        "seed": base.seed,
        "init_jobs": base.init_jobs,
        "new_jobs": group.new_jobs,
        "due_group": due_group,
        "k": k_value,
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
        "mk_after_mean", "mk_after_std", "td_old_after_mean", "td_old_after_std",
        "td_new_after_mean", "td_new_after_std", "td_total_after_mean", "td_total_after_std",
        "old_flip_mean", "old_flip_std", "old_mchg_mean", "old_mchg_std",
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
            ("td_old_after", "td_old_after"),
            ("td_new_after", "td_new_after"),
            ("td_total_after", "td_total_after"),
            ("old_flip_count", "old_flip"),
            ("old_machine_change_count", "old_mchg"),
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
        "mk_after_mean", "td_old_after_mean", "td_new_after_mean", "td_total_after_mean",
        "old_flip_mean", "old_mchg_mean",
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
                "td_old_after_mean": _mean_std(values("td_old_after"))[0],
                "td_new_after_mean": _mean_std(values("td_new_after"))[0],
                "td_total_after_mean": _mean_std(values("td_total_after"))[0],
                "old_flip_mean": _mean_std(values("old_flip_count"))[0],
                "old_mchg_mean": _mean_std(values("old_machine_change_count"))[0],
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
        "mk_after_mean", "td_old_after_mean", "td_new_after_mean", "td_total_after_mean",
        "old_flip_mean", "old_mchg_mean",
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
                "td_old_after_mean": _mean_std(values("td_old_after"))[0],
                "td_new_after_mean": _mean_std(values("td_new_after"))[0],
                "td_total_after_mean": _mean_std(values("td_total_after"))[0],
                "old_flip_mean": _mean_std(values("old_flip_count"))[0],
                "old_mchg_mean": _mean_std(values("old_machine_change_count"))[0],
            }
        )
    _write_csv(path, result, fields)
    return result


def _plot_case(path: Path, base: BaseCase, case_id: str, outcome_rows: dict[str, list[dict[str, Any]]], t_cut: float) -> None:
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
            ax.barh(int(row["machine"]), duration, left=start, height=0.75, color=color, alpha=alpha, edgecolor="black", linewidth=0.25)
        ax.axvline(float(t_cut), color="black", linestyle="--", linewidth=1.0)
        ax.set_ylabel("M")
        ax.set_yticks(range(base.n_machines))
        ax.set_title("Initial schedule" if method == "before" else method)
        ax.grid(axis="x", alpha=0.25)
    axes[-1].set_xlabel("Absolute time")
    fig.suptitle(f"Urgent insertion benchmark | {case_id} | t_cut={t_cut:.2f}")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _write_report(
    path: Path,
    args: argparse.Namespace,
    summary: list[dict[str, Any]],
    method_summary: list[dict[str, Any]],
    case_count: int,
    output_dir: Path,
) -> None:
    available_methods = {str(row["method"]) for row in summary}
    reference_method = "full_ppo_reference" if "full_ppo_reference" in available_methods else "full_ppo"
    stability_method = "full_ppo_stability" if "full_ppo_stability" in available_methods else None
    reference_model_display = args.model_path or args.reference_model_path
    method_labels = {
        "greedy": "Greedy",
        "greedy_alns": "Greedy + Restricted ALNS",
        "greedy_beam3": "Greedy + Beam-3",
        "greedy_beam3_alns": "Greedy + Beam-3 + Restricted ALNS",
        "regret2": "Regret-2",
        "regret2_alns": "Regret-2 + Restricted ALNS",
        "regret2_beam5": "Regret-2 + Beam-5",
        "regret2_beam5_alns": "Regret-2 + Beam-5 + Restricted ALNS",
        "paper_pareto_astar": "Paper Pareto-A*",
        "full_ppo_reference": "Reference PPO",
        "full_ppo": "Reference PPO",
        "full_ppo_stability": "Stability PPO",
    }
    fixed_method_order = [
        "greedy",
        "greedy_alns",
        "greedy_beam3",
        "greedy_beam3_alns",
        "regret2",
        "regret2_alns",
        "regret2_beam5",
        "regret2_beam5_alns",
        "paper_pareto_astar",
    ]
    fixed_methods = [method for method in fixed_method_order if method in available_methods]
    if getattr(args, "random_cases", False):
        scope_k = (
            f"urgent Uniform({args.urgent_k_low}, {args.urgent_k_high}) and "
            f"normal Uniform({args.normal_k_low}, {args.normal_k_high})"
        )
        scope_tcut = f"Uniform({args.tcut_low}, {args.tcut_high}) * initial_makespan"
    else:
        scope_k = f"{args.k_values}"
        scope_tcut = f"{args.tcut_fraction} * initial_makespan"
    lines = [
        "# Urgent Job Insertion Benchmark Report",
        "",
        "## Scope",
        "",
        f"- Cases: `{case_count}`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.",
        f"- Initial jobs: `{args.init_jobs}`; inserted jobs: `{args.new_jobs}`; k sampling: `{scope_k}`.",
        f"- Cut rule: `t_cut = {scope_tcut}`; all new jobs arrive at `t_cut`.",
        "- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.",
        "- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.",
        "- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.",
        "",
        "## Compared Methods",
        "",
    ]
    descriptions = {
        "greedy": "due/work-priority sequential insertion.",
        "greedy_alns": "Greedy initial solution followed by restricted destroy/repair over new jobs only.",
        "greedy_beam3": "Greedy job order with Beam-3 insertion states.",
        "greedy_beam3_alns": "Greedy + Beam-3 followed by restricted destroy/repair over new jobs only.",
        "regret2": "Regret-2 first-operation lookahead followed by sequential insertion.",
        "regret2_alns": "Regret-2 plus restricted destroy/repair over new jobs only.",
        "regret2_beam5": "Regret-2 job selection with Beam-5 insertion states.",
        "regret2_beam5_alns": "Beam-5 followed by restricted destroy/repair over new jobs only.",
        "paper_pareto_astar": "Adaptation of the local PDF algorithm using Pareto filtering of `G`, `H`, and `F`.",
        "full_ppo_reference": "Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.",
        "full_ppo": "Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.",
        "full_ppo_stability": "Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.",
    }
    for method in [*fixed_methods, reference_method, *( [stability_method] if stability_method else [])]:
        if method in available_methods:
            lines.append(f"- `{method}` ({method_labels.get(method, method)}): {descriptions.get(method, 'Compared method.')}")
    lines += [
        "",
        "## Paper Adaptation",
        "",
        f"The source is `{(ROOT / 'A+Job+Insertion+Algorithm+for+DynamicFlexible+Job+Shop+Scheduling+Problems.pdf').as_posix()}`. The paper optimizes makespan for a dynamic FJSP insertion problem. Here it is adapted to the user's fixed-backbone constraint: old assignment/order is never changed, and only new operations are searched. The final TD values are reported for comparison, but TD is not part of the paper's original `G/H/F` rule.",
        "",
        "## Aggregate Results",
        "",
        "| Method | Feasible | Runtime ms mean/std | MK mean/std | Old TD mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in method_summary:
        lines.append(
            f"| {row['method']} | {float(row['feasible_rate']):.3f} | {float(row['runtime_ms_mean']):.2f}/{float(row['runtime_ms_std']):.2f} | "
            f"{float(row['mk_after_mean']):.2f}/{float(row['mk_after_std']):.2f} | "
            f"{float(row['td_old_after_mean']):.2f}/{float(row['td_old_after_std']):.2f} | "
            f"{float(row['td_new_after_mean']):.2f}/{float(row['td_new_after_std']):.2f} | "
            f"{float(row['td_total_after_mean']):.2f}/{float(row['td_total_after_std']):.2f} | "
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
        "| Due group | Method | Cases | Runtime ms | MK | Total TD | Old flips | Old MChg |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (due_group, method), items in sorted(due_grouped.items()):
        lines.append(
            f"| {due_group} | {method_labels.get(method, method)} | {len(items)} | "
            f"{_mean_std([float(item['runtime_ms']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['mk_after']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['td_total_after']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['old_flip_count']) for item in items])[0]:.2f} | "
            f"{_mean_std([float(item['old_machine_change_count']) for item in items])[0]:.2f} |"
        )
    summary_by_method = {str(row["method"]): row for row in method_summary}
    fixed_summary = [summary_by_method[method] for method in fixed_methods]
    best_fixed_td = min(fixed_summary, key=lambda row: float(row["td_total_after_mean"]))
    best_fixed_mk = min(fixed_summary, key=lambda row: float(row["mk_after_mean"]))
    fastest_fixed = min(fixed_summary, key=lambda row: float(row["runtime_ms_mean"]))
    reference_ppo_row = summary_by_method[reference_method]
    stability_ppo_row = summary_by_method[stability_method] if stability_method is not None else None
    comparison_notes: list[str] = []
    if {"regret2", "regret2_beam5", "regret2_beam5_alns"}.issubset(summary_by_method):
        regret2_row = summary_by_method["regret2"]
        beam5_row = summary_by_method["regret2_beam5"]
        beam5_alns_row = summary_by_method["regret2_beam5_alns"]
        beam_td_gain = 100.0 * (
            float(regret2_row["td_total_after_mean"]) - float(beam5_row["td_total_after_mean"])
        ) / max(float(regret2_row["td_total_after_mean"]), 1e-9)
        alns_td_gain = 100.0 * (
            float(beam5_row["td_total_after_mean"]) - float(beam5_alns_row["td_total_after_mean"])
        ) / max(float(beam5_row["td_total_after_mean"]), 1e-9)
        alns_runtime_change = 100.0 * (
            float(beam5_alns_row["runtime_ms_mean"]) - float(beam5_row["runtime_ms_mean"])
        ) / max(float(beam5_row["runtime_ms_mean"]), 1e-9)
        comparison_notes.extend(
            [
                f"- Beam-5 reduces mean total TD by `{beam_td_gain:.1f}%` versus Regret-2, but its mean runtime is `{float(beam5_row['runtime_ms_mean']):.2f}` ms versus `{float(regret2_row['runtime_ms_mean']):.2f}` ms.",
                f"- Restricted ALNS after Beam-5 changes mean total TD by `{alns_td_gain:.2f}%` and changes mean runtime by `+{alns_runtime_change:.1f}%`.",
            ]
        )
    if {"greedy", "greedy_alns"}.issubset(summary_by_method):
        greedy_row = summary_by_method["greedy"]
        greedy_alns_row = summary_by_method["greedy_alns"]
        gain = 100.0 * (
            float(greedy_row["td_total_after_mean"]) - float(greedy_alns_row["td_total_after_mean"])
        ) / max(float(greedy_row["td_total_after_mean"]), 1e-9)
        comparison_notes.append(
            f"- Greedy + ALNS changes mean total TD by `{gain:.1f}%` versus Greedy and changes mean runtime from `{float(greedy_row['runtime_ms_mean']):.2f}` to `{float(greedy_alns_row['runtime_ms_mean']):.2f}` ms."
        )
    if {"greedy", "greedy_beam3"}.issubset(summary_by_method):
        greedy_row = summary_by_method["greedy"]
        greedy_beam3_row = summary_by_method["greedy_beam3"]
        gain = 100.0 * (
            float(greedy_row["td_total_after_mean"]) - float(greedy_beam3_row["td_total_after_mean"])
        ) / max(float(greedy_row["td_total_after_mean"]), 1e-9)
        comparison_notes.append(
            f"- Greedy + Beam-3 changes mean total TD by `{gain:.1f}%` versus Greedy and changes mean runtime from `{float(greedy_row['runtime_ms_mean']):.2f}` to `{float(greedy_beam3_row['runtime_ms_mean']):.2f}` ms."
        )
    if {"greedy", "greedy_beam3_alns"}.issubset(summary_by_method):
        greedy_row = summary_by_method["greedy"]
        greedy_beam3_alns_row = summary_by_method["greedy_beam3_alns"]
        gain = 100.0 * (
            float(greedy_row["td_total_after_mean"]) - float(greedy_beam3_alns_row["td_total_after_mean"])
        ) / max(float(greedy_row["td_total_after_mean"]), 1e-9)
        comparison_notes.append(
            f"- Greedy + Beam-3 + ALNS changes mean total TD by `{gain:.1f}%` versus Greedy and changes mean runtime from `{float(greedy_row['runtime_ms_mean']):.2f}` to `{float(greedy_beam3_alns_row['runtime_ms_mean']):.2f}` ms."
        )
    feasible_rows = [row for row in summary if int(row["feasible"])]
    if feasible_rows:
        best_td = min(feasible_rows, key=lambda row: float(row["td_total_after"]))
        best_mk = min(feasible_rows, key=lambda row: float(row["mk_after"]))
        lines += [
            "",
            "## Interpretation",
            "",
            f"- Best single feasible case by total TD: `{best_td['method']}` on `{best_td['case_id']}` (`{float(best_td['td_total_after']):.2f}`). This is not an aggregate winner; use `method_summary.csv` for means/std.",
            f"- Best single feasible case by makespan: `{best_mk['method']}` on `{best_mk['case_id']}` (`{float(best_mk['mk_after']):.2f}`).",
            f"- Among fixed-Backbone methods, `{best_fixed_td['method']}` has the lowest mean total TD (`{float(best_fixed_td['td_total_after_mean']):.2f}`), while `{best_fixed_mk['method']}` has the lowest mean MK (`{float(best_fixed_mk['mk_after_mean']):.2f}`).",
            f"- `{fastest_fixed['method']}` is the fastest fixed-Backbone method at `{float(fastest_fixed['runtime_ms_mean']):.2f}` ms mean. `{reference_method}` is not a fixed-Backbone alternative: it has mean old flips `{float(reference_ppo_row['old_flip_mean']):.2f}` and old machine changes `{float(reference_ppo_row['old_mchg_mean']):.2f}`.",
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
        f"- Position cap: `{args.position_cap}` (`0` means every future queue slot). In this full sweep, cap `2` evaluates the first and last legal future queue anchors per eligible machine; exhaustive all-slot search remains available but is combinatorially expensive.",
        f"- Beam width: `{args.beam_width}`. ALNS iterations/time limit: `{args.alns_iterations}` / `{args.alns_time_limit}` seconds.",
        f"- Paper expansion/candidate limits: `{args.paper_expansions}` / `{args.paper_candidate_limit}`.",
        f"- Output directory: `{output_dir.as_posix()}`.",
        f"- Failed rows: `{len(failed)}`; failures are retained instead of silently falling back to another method.",
        "",
        "## Files",
        "",
        "- `summary.csv`: one row per case and method.",
        "- `method_summary.csv`: mean/std across cases for each method.",
        "- `due_method_summary.csv`: method means separated into urgent and normal due groups.",
        "- `group_summary.csv`: grouped means by new-job count, k value, and method.",
        "- `schedule_details.csv`: operation-level before/after schedule details.",
        "- `case_metadata.csv`: fixed case generation metadata.",
        "- `gantt/`: one multi-panel Gantt chart per case.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(_default_config_path()))
    parser.add_argument("--model-path", default="", help="Backward-compatible alias for --reference-model-path.")
    parser.add_argument("--reference-model-path", default="trained_weights/lower_level/referencePPO.pth")
    parser.add_argument("--stability-model-path", default="trained_weights/lower_level/stabilityPPO.pth")
    parser.add_argument("--output-dir", default="analysis_results/urgent_insertion_benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--init-jobs", nargs="+", type=int, default=[50])
    parser.add_argument("--new-jobs", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--k-values", nargs="+", type=float, default=[5.0, 1.0, 0.0, -0.5, -1.0, -1.5])
    parser.add_argument("--tcut-fraction", type=float, default=0.5)
    parser.add_argument("--random-cases", action="store_true", help="Sample urgent/normal k and t_cut per paired case.")
    parser.add_argument("--due-groups", nargs="+", default=["urgent", "normal"])
    parser.add_argument("--urgent-k-low", type=float, default=-1.0)
    parser.add_argument("--urgent-k-high", type=float, default=1.0)
    parser.add_argument("--normal-k-low", type=float, default=1.0)
    parser.add_argument("--normal-k-high", type=float, default=3.0)
    parser.add_argument("--tcut-low", type=float, default=0.1)
    parser.add_argument("--tcut-high", type=float, default=0.8)
    parser.add_argument("--position-cap", type=int, default=2, help="Maximum sampled positions per machine; 0 evaluates all future slots.")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--alns-iterations", type=int, default=8)
    parser.add_argument("--alns-time-limit", type=float, default=0.25)
    parser.add_argument("--paper-expansions", type=int, default=150)
    parser.add_argument("--paper-candidate-limit", type=int, default=8)
    parser.add_argument("--mk-weight", type=float, default=0.5)
    parser.add_argument("--td-weight", type=float, default=0.5)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Methods to run; omit to keep the legacy benchmark method set.",
    )
    parser.add_argument("--report-only", default="", help="Regenerate report/aggregates from an existing benchmark run directory.")
    return parser


def main() -> None:
    args = _parser().parse_args(ORIGINAL_ARGV[1:])
    if args.report_only:
        run_dir = Path(args.report_only)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        summary_path = run_dir / "summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"Existing benchmark summary not found: {summary_path}")
        with summary_path.open(encoding="utf-8-sig", newline="") as handle:
            summary_rows = list(csv.DictReader(handle))
        method_summary = _write_method_summary(run_dir / "method_summary.csv", summary_rows)
        _write_group_summary(run_dir / "group_summary.csv", summary_rows)
        _write_due_method_summary(run_dir / "due_method_summary.csv", summary_rows)
        _write_report(
            run_dir / "report.md",
            args,
            summary_rows,
            method_summary,
            len({row["case_id"] for row in summary_rows}),
            run_dir,
        )
        print(f"[DONE] report={run_dir / 'report.md'}")
        print(f"[DONE] group_summary={run_dir / 'group_summary.csv'}")
        return
    reference_path = Path(args.model_path or args.reference_model_path)
    if not reference_path.is_absolute():
        reference_path = ROOT / reference_path
    stability_path = Path(args.stability_model_path)
    if not stability_path.is_absolute():
        stability_path = ROOT / stability_path
    for checkpoint in (reference_path, stability_path):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Lower PPO checkpoint not found: {checkpoint}")
    if not 0.0 < float(args.tcut_fraction) < 1.0:
        raise ValueError("--tcut-fraction must be between 0 and 1.")
    if args.random_cases:
        if not 0.0 < float(args.tcut_low) < float(args.tcut_high) < 1.0:
            raise ValueError("Random t_cut bounds must satisfy 0 < low < high < 1.")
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
    if args.random_cases:
        case_count = len(args.seeds) * len(args.init_jobs) * len(args.new_jobs) * len(args.due_groups)
    else:
        case_count = len(args.seeds) * len(args.init_jobs) * len(args.new_jobs) * len(args.k_values)
    print(f"[INIT] cases={case_count}")
    reference_ppo = _load_policy(reference_path, stability_enabled=False)
    stability_ppo = _load_policy(stability_path, stability_enabled=True)
    legacy_methods = [
        "greedy",
        "regret2",
        "regret2_alns",
        "regret2_beam5",
        "regret2_beam5_alns",
        "paper_pareto_astar",
        "full_ppo_reference",
        "full_ppo_stability",
    ]
    known_methods = set(legacy_methods) | {
        "greedy_alns",
        "greedy_beam3",
        "greedy_beam3_alns",
    }
    methods = list(args.methods) if args.methods else legacy_methods
    unknown_methods = [method for method in methods if method not in known_methods]
    if unknown_methods:
        raise ValueError(f"Unknown benchmark method(s): {unknown_methods}")
    if not methods:
        raise ValueError("At least one benchmark method is required.")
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
                float(args.tcut_fraction),
            )
            groups = {new_jobs: _new_group(int(seed), int(init_jobs), int(new_jobs)) for new_jobs in args.new_jobs}
            for new_jobs, group in groups.items():
                if args.random_cases:
                    case_rng = np.random.default_rng(
                        int(seed) * 1_000_003 + int(init_jobs) * 10_007 + int(new_jobs) * 101
                    )
                    tcut_ratio = float(case_rng.uniform(float(args.tcut_low), float(args.tcut_high)))
                    case_base = replace(base_template, t_cut=float(base_template.initial_mk * tcut_ratio))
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
                        case_specs.append((due_group, float(k_rng.uniform(low, high))))
                else:
                    case_base = base_template
                    case_specs = [("", float(k_value)) for k_value in args.k_values]
                for due_group, k_value in case_specs:
                    case_count += 1
                    base = case_base
                    case_id = _case_id(seed, init_jobs, new_jobs, k_value, due_group)
                    tcut_ratio = float(base.t_cut / max(base.initial_mk, 1e-8))
                    print(f"[CASE {case_count}] {case_id} t_cut={base.t_cut:.2f} tcut_ratio={tcut_ratio:.3f}")
                    metadata_rows.append(
                        {
                            "case_id": case_id,
                            "seed": seed,
                            "init_jobs": init_jobs,
                            "new_jobs": new_jobs,
                            "due_group": due_group,
                            "k": k_value,
                            "tcut_ratio": tcut_ratio,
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
                            "new_due_rel_min": float(min(k_value * value for value in group.work_by_job.values())),
                            "new_due_rel_mean": float(np.mean([k_value * value for value in group.work_by_job.values()])),
                            "new_due_rel_max": float(max(k_value * value for value in group.work_by_job.values())),
                        }
                    )
                    case_rows: dict[str, list[dict[str, Any]]] = {"before": [dict(row) for row in base.initial_rows]}
                    for method in methods:
                        if method == "full_ppo_reference":
                            outcome = _full_ppo_outcome(
                                reference_ppo,
                                base,
                                group,
                                float(k_value),
                                args.mk_weight,
                                args.td_weight,
                                method_name=method,
                                stability_enabled=False,
                            )
                        elif method == "full_ppo_stability":
                            outcome = _full_ppo_outcome(
                                stability_ppo,
                                base,
                                group,
                                float(k_value),
                                args.mk_weight,
                                args.td_weight,
                                method_name=method,
                                stability_enabled=True,
                            )
                        else:
                            state = _make_state(base, group, float(k_value))
                            outcome = _heuristic_outcome(method, state, args, int(seed) + int(init_jobs) + int(new_jobs))
                        summary_rows.append(
                            _summary_row(
                                base,
                                group,
                                float(k_value),
                                outcome,
                                args.mk_weight,
                                args.td_weight,
                                due_group=due_group,
                            )
                        )
                        case_rows[method] = outcome.rows
                        detail_rows.extend(_detail_rows(base, case_id, method, "after", outcome.rows))
                    detail_rows.extend(_detail_rows(base, case_id, "initial", "before", base.initial_rows))
                    _plot_case(gantt_dir / f"{case_id}.png", base, case_id, case_rows, base.t_cut)

    summary_fields = [
        "case_id", "seed", "init_jobs", "new_jobs", "due_group", "k", "tcut_ratio", "t_cut", "arrival_time_min", "arrival_time_max",
        "method", "feasible", "runtime_ms", "mk_before", "td_old_before", "mk_after", "td_old_after",
        "td_new_after", "td_total_after", "delta_mk", "delta_td_old", "delta_td_total", "old_flip_count",
        "old_machine_change_count", "old_start_shift_mean", "old_start_shift_max", "old_start_shift_q75",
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
    _write_due_method_summary(run_dir / "due_method_summary.csv", summary_rows)
    _write_report(run_dir / "report.md", args, summary_rows, method_summary, case_count, run_dir)
    print(f"[DONE] output={run_dir}")
    print(f"[DONE] summary={run_dir / 'summary.csv'}")
    print(f"[DONE] report={run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
