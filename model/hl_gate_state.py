import numpy as np

HL_GATE_STATE_DIM = 34
HL_GATE_STATE_SCHEMA = "state34_tail_negative_log_count_v1"
HL_DUE_DATE_TD_INCREASE_STATE_SCHEMA = "state35_due_date_td_increase_v1"
HL_DUE_DATE_MEMORY_STATE_SCHEMA = "state40_due_date_memory_v1"
HL_DUE_DATE_MEMORY_STATE_DIM = 6
HL_DUE_DATE_GREEDY_STATE_SCHEMA = "state43_due_date_greedy_candidate_v1"
HL_DUE_DATE_GREEDY_STATE_DIM = 3
HL_WIP_OPTIMISTIC_NEGATIVE_SLACK_KEY = "wip_optimistic_negative_slack_sum"
HL_LL_BUFFER_EMBED_DIM = 128
HL_STATE45_PRIORITY4_DROP = (1, 6, 8, 9, 12, 16, 17, 22, 23, 26, 29, 39)
HL_STATE45_PRIORITY4_KEEP = tuple(i for i in range(45) if i not in HL_STATE45_PRIORITY4_DROP)
HL_STATE45_PRIORITY4_NO_S28_KEEP = tuple(i for i in HL_STATE45_PRIORITY4_KEEP if i != 28)
HL_STATE33_SELECTED6_DROP = (12, 15, 20, 23, 25, 32)
HL_STATE33_SELECTED6_KEEP = tuple(
    original for i, original in enumerate(HL_STATE45_PRIORITY4_KEEP) if i not in HL_STATE33_SELECTED6_DROP
)
HL_STATE33_REMAINING7_DROP = (3, 5, 6, 8, 13, 19, 28)
HL_STATE33_PRIORITY3_DROP = HL_STATE33_SELECTED6_DROP + HL_STATE33_REMAINING7_DROP
HL_STATE33_PRIORITY3_KEEP = tuple(
    original for i, original in enumerate(HL_STATE45_PRIORITY4_KEEP) if i not in HL_STATE33_PRIORITY3_DROP
)
# Index of the explicit episode-position flag in the manual state vector.
HL_IS_LAST_STEP_INDEX = 25


def _wip_extension_count(config) -> int:
    bound = bool(getattr(config, "hl_use_wip_optimistic_negative_slack_state", False))
    gap = bool(getattr(config, "hl_use_wip_td_gap_state", False))
    if gap and not bound:
        raise ValueError("WIP TD gap requires the optimistic negative slack state")
    return int(bound) + int(gap)


def _full_manual_state_dim(config) -> int:
    extra = _wip_extension_count(config)
    if getattr(config, "hl_use_due_date_greedy_candidate_state", False):
        if not getattr(config, "hl_use_due_date_memory_state", False):
            raise ValueError("Due-date Greedy candidate state requires the due-date memory state")
        return HL_GATE_STATE_DIM + HL_DUE_DATE_MEMORY_STATE_DIM + HL_DUE_DATE_GREEDY_STATE_DIM + extra
    if getattr(config, "hl_use_due_date_memory_state", False):
        return HL_GATE_STATE_DIM + HL_DUE_DATE_MEMORY_STATE_DIM + extra
    return HL_GATE_STATE_DIM + int(bool(getattr(config, "hl_use_due_date_td_increase_state", False))) + extra


def _manual_state_keep_indices(config):
    priority4 = bool(getattr(config, "hl_ablate_state45_priority4", False))
    drop_s28 = bool(getattr(config, "hl_ablate_state45_s28", False))
    current_time = bool(getattr(config, "hl_state45_s28_use_current_time", False))
    selected6 = bool(getattr(config, "hl_ablate_state33_selected6", False))
    remaining7 = bool(getattr(config, "hl_ablate_state33_remaining7", False))
    if remaining7 and not selected6:
        raise ValueError("The remaining-seven ablation requires the State27 CurrentTime layout")
    if selected6:
        if not priority4 or not current_time or drop_s28:
            raise ValueError("The six-feature ablation requires the State33 CurrentTime layout")
        return HL_STATE33_PRIORITY3_KEEP if remaining7 else HL_STATE33_SELECTED6_KEEP
    if current_time and (not priority4 or drop_s28):
        raise ValueError("Replacing s28 with current time requires the priority-4 State33 layout with s28 retained")
    if drop_s28:
        if not priority4:
            raise ValueError("s28 ablation requires the priority-4 State33 layout")
        return HL_STATE45_PRIORITY4_NO_S28_KEEP
    return HL_STATE45_PRIORITY4_KEEP if priority4 else None


def get_hl_manual_state_dim(config=None) -> int:
    dimension = _full_manual_state_dim(config)
    keep = _manual_state_keep_indices(config)
    if keep is not None:
        if dimension != 45:
            raise ValueError("Priority-4 ablation requires the full State45 feature layout")
        return len(keep)
    return dimension


def get_hl_manual_state_schema(config=None) -> str:
    dimension = get_hl_manual_state_dim(config)
    if getattr(config, "hl_ablate_state33_remaining7", False):
        return f"state{dimension}_from_state45_priority4_current_time_priority3_v1"
    if getattr(config, "hl_ablate_state33_selected6", False):
        return f"state{dimension}_from_state45_priority4_current_time_selected6_v1"
    if getattr(config, "hl_state45_s28_use_current_time", False):
        return f"state{dimension}_from_state45_priority4_current_time_v1"
    if getattr(config, "hl_ablate_state45_s28", False):
        return f"state{dimension}_from_state45_priority4_no_s28_v1"
    if getattr(config, "hl_ablate_state45_priority4", False):
        return f"state{dimension}_from_state45_priority4_v1"
    if getattr(config, "hl_use_due_date_greedy_candidate_state", False):
        schema = HL_DUE_DATE_GREEDY_STATE_SCHEMA
    elif getattr(config, "hl_use_due_date_memory_state", False):
        schema = HL_DUE_DATE_MEMORY_STATE_SCHEMA
    elif getattr(config, "hl_use_due_date_td_increase_state", False):
        schema = HL_DUE_DATE_TD_INCREASE_STATE_SCHEMA
    else:
        schema = HL_GATE_STATE_SCHEMA
    if getattr(config, "hl_use_wip_optimistic_negative_slack_state", False):
        extension = "wip_optimistic_negative_slack"
        if getattr(config, "hl_use_wip_td_gap_state", False):
            extension += "_td_gap"
        return f"state{dimension}_{extension}_{schema.split('_', 1)[1]}"
    return schema


def get_hl_is_last_step_index(config=None) -> int:
    """WIP extensions precede the episode-position flag."""
    index = HL_IS_LAST_STEP_INDEX + _wip_extension_count(config)
    keep = _manual_state_keep_indices(config)
    if keep is not None:
        get_hl_manual_state_dim(config)
        return keep.index(index)
    return index


def project_hl_manual_state(obs: np.ndarray, config=None, *, current_time_scaled=None) -> np.ndarray:
    keep = _manual_state_keep_indices(config)
    if keep is None:
        return obs
    get_hl_manual_state_dim(config)
    if obs.shape[-1] != 45:
        raise ValueError(f"Priority-4 ablation expects 45 source features, got {obs.shape[-1]}")
    projected = obs[..., keep]
    if getattr(config, "hl_state45_s28_use_current_time", False):
        if current_time_scaled is None:
            raise ValueError("The s28 replacement requires the scaled current simulation time")
        projected[..., keep.index(28)] = current_time_scaled
    return projected


def get_hl_gate_state_dim(config=None) -> int:
    """Return the actual high-level observation dimension for the active config."""
    manual_dim = get_hl_manual_state_dim(config)
    if config is not None and bool(getattr(config, "hl_use_ll_buffer_embedding", False)):
        return manual_dim + int(getattr(config, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM))
    return manual_dim


def compute_buffer_slack_stats(buffer_jobs, due_dates=None, reference_time: float = 0.0):
    """Aggregate buffer slack using the supplied reference time."""
    jobs = list(buffer_jobs or [])
    empty = {
        "negative_slack_ratio": 0.0,
        "negative_slack_count": 0,
        "min_slack": 0.0,
        "max_slack": 0.0,
        "avg_slack": 0.0,
        "slack_std": 0.0,
        "slack_q25": 0.0,
        "negative_slack_sum": 0.0,
        "total_work": 0.0,
    }
    if not jobs:
        return empty

    due_dates = due_dates or {}
    slacks = []
    total_work = 0.0
    negative_slack_sum = 0.0
    for job in jobs:
        meta = getattr(job, "meta", {}) or {}
        work = float(meta.get("total_proc_time", 0.0) or 0.0)
        if work <= 0.0:
            work = sum(
                float(getattr(op, "avg_proc_time", 0.0) or 0.0)
                for op in getattr(job, "operations", []) or []
            )
        work = max(0.0, work)
        job_id = getattr(job, "job_id", None)
        due = due_dates.get(job_id, meta.get("due_date", reference_time))
        slack = float(due) - float(reference_time) - work
        slacks.append(slack)
        total_work += work
        if slack < 0.0:
            negative_slack_sum += -slack

    values = np.asarray(slacks, dtype=float)
    return {
        "negative_slack_ratio": float(np.mean(values < 0.0)),
        "negative_slack_count": int(np.count_nonzero(values < 0.0)),
        "min_slack": float(np.min(values)),
        "max_slack": float(np.max(values)),
        "avg_slack": float(np.mean(values)),
        "slack_std": float(np.std(values)),
        "slack_q25": float(np.percentile(values, 25)),
        "negative_slack_sum": float(negative_slack_sum),
        "total_work": float(total_work),
    }


class CumulativeArrivalStats:
    """Episode-local arrival history, frozen at each job's arrival time."""

    def __init__(self, start_time: float = 0.0):
        self.start_time = float(start_time)
        self.event_count = 0
        self.job_count = 0
        self.last_arrival_time = self.start_time
        self._slack_mean = 0.0
        self._slack_m2 = 0.0

    def record(self, t_arrival: float, jobs, due_dates=None):
        t_arrival = float(t_arrival)
        if not np.isfinite(t_arrival) or t_arrival < self.last_arrival_time:
            raise ValueError("Arrival times must be finite and nondecreasing")
        jobs = list(jobs or [])
        self.event_count += 1
        self.last_arrival_time = t_arrival
        if not jobs:
            return
        batch = compute_buffer_slack_stats(jobs, due_dates, t_arrival)
        count = len(jobs)
        total = self.job_count + count
        delta = batch["avg_slack"] - self._slack_mean
        # Merge batch moments: each job, not each burst, has equal weight.
        self._slack_m2 += (
            count * batch["slack_std"] ** 2
            + delta ** 2 * self.job_count * count / total
        )
        self._slack_mean += delta * count / total
        self.job_count = total

    def snapshot(self, t_now: float) -> dict:
        t_now = float(t_now)
        if not np.isfinite(t_now) or t_now < self.last_arrival_time:
            raise ValueError("History cannot be observed before its latest arrival")
        elapsed = max(0.0, t_now - self.start_time)
        return {
            "arrival_event_rate": self.event_count / elapsed if elapsed > 0.0 else 0.0,
            "arrival_mean_jobs": self.job_count / self.event_count if self.event_count else 0.0,
            "arrival_slack_mean": self._slack_mean if self.job_count else 0.0,
            "arrival_slack_std": float(np.sqrt(max(0.0, self._slack_m2 / self.job_count)))
            if self.job_count else 0.0,
        }


def compute_wip_machine_tail_stats(
    machine_free_time: np.ndarray,
    t_now: float,
    n_machines: int,
):
    """Return the average current-plan machine tail and its gap from now."""
    n_machines = int(n_machines)
    if n_machines <= 0:
        return {
            "avg_machine_last_completion_time": 0.0,
            "avg_machine_tail_gap": 0.0,
        }

    tails = np.full(n_machines, float(t_now), dtype=float)
    values = np.asarray(machine_free_time, dtype=float).reshape(-1)
    count = min(n_machines, values.size)
    if count:
        valid = np.isfinite(values[:count])
        tails[:count] = np.where(
            valid,
            np.maximum(float(t_now), values[:count]),
            tails[:count],
        )
    average_tail = float(np.mean(tails))
    return {
        "avg_machine_last_completion_time": average_tail,
        "avg_machine_tail_gap": max(0.0, average_tail - float(t_now)),
    }


def compute_buffer_wip_tail_slack_stats(buffer_jobs, due_dates, wip_machine_tail_stats):
    """Historical average-tail diagnostics, not the current policy definition."""
    return compute_buffer_slack_stats(
        buffer_jobs,
        due_dates,
        reference_time=wip_machine_tail_stats["avg_machine_last_completion_time"],
    )


def earliest_machine_free_time(machine_free_time, t_now: float) -> float:
    """Use every finite machine tail, never a reference before the current time."""
    values = np.asarray(machine_free_time, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    return max(float(t_now), float(np.min(finite))) if finite.size else float(t_now)


def compute_buffer_tail_slack_stats(buffer_jobs, machine_free_time, t_now: float):
    """Aggregate all buffer jobs using the same metadata and tail as Greedy."""
    reference = earliest_machine_free_time(machine_free_time, t_now)
    return compute_buffer_slack_stats(buffer_jobs, reference_time=reference)


def _buffer_machine_demand_stats(buffer_jobs, machine_free_time, t_now: float, n_machines: int):
    n_machines = int(n_machines)
    if n_machines <= 0:
        return 0.0, 0.0

    demand = np.zeros(n_machines, dtype=float)
    for job in buffer_jobs or []:
        for op in getattr(job, "operations", []) or []:
            time_row = getattr(op, "time_row", None)
            if time_row is None:
                machine_times = getattr(op, "machine_times", None)
                if machine_times:
                    row = np.zeros(n_machines, dtype=float)
                    for key, val in machine_times.items():
                        try:
                            idx = int(key)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= idx < n_machines and float(val) > 0:
                            row[idx] = float(val)
                    time_row = row
            if time_row is None:
                continue
            row = np.asarray(time_row, dtype=float)
            if row.size < n_machines:
                row = np.pad(row, (0, n_machines - row.size), mode="constant")
            elif row.size > n_machines:
                row = row[:n_machines]
            valid = row > 0
            compat_count = int(np.sum(valid))
            if compat_count <= 0:
                continue
            demand[valid] += row[valid] / float(compat_count)

    total_demand = float(np.sum(demand))
    if total_demand <= 1e-12:
        return 0.0, 0.0

    demand_norm = demand / total_demand
    demand_max_share = float(np.max(demand_norm))

    load = np.maximum(0.0, np.asarray(machine_free_time, dtype=float)[:n_machines] - float(t_now))
    if load.size < n_machines:
        load = np.pad(load, (0, n_machines - load.size), mode="constant")
    total_load = float(np.sum(load))
    if total_load <= 1e-12:
        load_overlap = 0.0
    else:
        load_norm = load / total_load
        load_overlap = float(np.sum(demand_norm * load_norm))

    return demand_max_share, load_overlap


def calculate_hl_gate_state(
    buffer_size: int,
    machine_free_time: np.ndarray,
    t_now: float,
    n_machines: int,
    obs_buffer_cap: int,
    time_scale: float,
    weighted_idle: float,
    unweighted_idle: float,
    buffer_stats: dict = None,
    wip_job_stats: dict = None,
    wip_op_count: float = 0.0,
    wip_machine_tail_stats: dict = None,
    inter_arrival_scaled: float = 0.0,
    is_last_step: bool = False,
    buffer_jobs=None,
    arrival_history_stats: dict = None,
    buffer_tail_slack_stats: dict = None,
    due_date_td_increase: float = None,
    due_date_memory_state: tuple = None,
    due_date_greedy_candidate_state: tuple = None,
    wip_optimistic_negative_slack_sum: float = None,
    include_wip_td_gap: bool = False,
) -> np.ndarray:
    """
    State vector for the high-level gate agent.
    """
    o0 = float(np.log1p(buffer_size))
    mft_abs = np.asarray(machine_free_time, dtype=float)
    rem = np.maximum(0.0, mft_abs - float(t_now))
    if rem.size > 0:
        avg_load, min_load, max_load, load_std = float(rem.mean()), float(rem.min()), float(rem.max()), float(np.std(rem))
    else:
        avg_load = min_load = max_load = load_std = 0.0

    o1, o2, o15, o10 = avg_load / time_scale, min_load / time_scale, (max_load - min_load) / time_scale, load_std / time_scale
    o3 = weighted_idle / time_scale
    o17 = unweighted_idle / time_scale

    buf_neg = buf_min = buf_avg = buf_std = 0.0
    buf_q25 = 0.0
    buf_neg_sum = buf_total_work = 0.0
    w_min = w_avg = w_rat = c_log = w_std = w_cnt = w_total_rem = 0.0
    w_op_cnt = p_td = 0.0
    wip_avg_machine_tail = wip_avg_machine_tail_gap = 0.0

    if buffer_stats:
        buf_neg = float(buffer_stats.get("buffer_neg_slack_ratio", 0.0))
        buf_min = float(buffer_stats.get("min_slack", 0.0)) / time_scale
        buf_avg = float(buffer_stats.get("avg_slack", 0.0)) / time_scale
        buf_std = float(buffer_stats.get("slack_std", 0.0)) / time_scale
        buf_q25 = float(buffer_stats.get("slack_q25", 0.0)) / time_scale
        buf_neg_sum = float(buffer_stats.get("neg_slack_sum", 0.0)) / time_scale
        buf_total_work = float(buffer_stats.get("total_work", 0.0)) / time_scale

    if wip_machine_tail_stats:
        wip_avg_machine_tail = float(
            wip_machine_tail_stats.get("avg_machine_last_completion_time", 0.0)
        ) / time_scale
        wip_avg_machine_tail_gap = float(
            wip_machine_tail_stats.get("avg_machine_tail_gap", 0.0)
        ) / time_scale

    if wip_job_stats:
        w_min = float(wip_job_stats.get("wip_job_min_slack", 0.0)) / time_scale
        w_avg = float(wip_job_stats.get("wip_job_avg_slack", 0.0)) / time_scale
        w_rat = float(wip_job_stats.get("wip_job_tardy_ratio", 0.0))
        p_td = float(wip_job_stats.get("wip_job_planned_td", 0.0))
        total_rem_work = float(wip_job_stats.get("wip_total_remaining_work", 0.0))
        w_total_rem = total_rem_work / time_scale
        c_log_raw = p_td / (total_rem_work + 1.0)
        c_log = float(np.clip(c_log_raw, 0.0, 10.0))
        w_std = float(wip_job_stats.get("wip_job_slack_std", 0.0)) / time_scale
        w_cnt_raw = max(0.0, float(wip_job_stats.get("wip_job_count", 0.0)))
        w_cnt = float(np.log1p(w_cnt_raw))
        w_op_cnt = max(0.0, float(wip_op_count or wip_job_stats.get("wip_op_count", 0.0)))

    w_op_log_count = float(np.log1p(w_op_cnt))
    w_slack_bound = (
        [] if wip_optimistic_negative_slack_sum is None
        else [wip_optimistic_negative_slack_sum / time_scale]
    )
    if include_wip_td_gap:
        if wip_optimistic_negative_slack_sum is None:
            raise ValueError("WIP TD gap requires an optimistic TD lower bound")
        w_slack_bound.append(max(0.0, p_td - wip_optimistic_negative_slack_sum) / time_scale)

    o18 = float(inter_arrival_scaled)
    o21, o22 = _buffer_machine_demand_stats(buffer_jobs, mft_abs, t_now, n_machines)
    o23 = float(1.0 if bool(is_last_step) else 0.0)
    history = arrival_history_stats or {}
    tail = buffer_tail_slack_stats
    if tail is None:
        tail = compute_buffer_tail_slack_stats(buffer_jobs, mft_abs, t_now)

    change_features = []
    if due_date_memory_state is not None:
        td, position, slack, op_count, work, due_shift = due_date_memory_state
        change_features = [td / time_scale, position, slack / time_scale,
                           op_count, work / time_scale, due_shift / time_scale]
    elif due_date_td_increase is not None:
        change_features = [max(0.0, due_date_td_increase) / time_scale]
    if due_date_greedy_candidate_state is not None:
        change_features.extend(value / time_scale for value in due_date_greedy_candidate_state)

    return np.array(
        [
            # Buffer: size, urgency, demand concentration, and load overlap.
            o0, buf_neg, buf_min, buf_avg, buf_std, buf_q25,
            buf_neg_sum, buf_total_work, o21, o22,
            # WIP: job urgency, work, and reorderable operation count.
            w_min, w_avg, w_rat, w_std, *w_slack_bound, w_cnt, c_log, w_total_rem, w_op_log_count,
            # Machine and schedule capacity.
            o1, o2, o10, o15, o3, o17,
            # Arrival timing and episode position.
            o18, o23,
            # WIP machine-tail timing.
            wip_avg_machine_tail, wip_avg_machine_tail_gap,
            # Cumulative arrival history, including the current arrival batch.
            float(history.get("arrival_event_rate", 0.0)) * time_scale,
            float(history.get("arrival_mean_jobs", 0.0)),
            float(history.get("arrival_slack_mean", 0.0)) / time_scale,
            float(history.get("arrival_slack_std", 0.0)) / time_scale,
            # All-buffer urgency at the earliest machine tail, not only five jobs.
            float(np.log1p(tail.get("negative_slack_count", 0))),
            float(tail.get("negative_slack_sum", 0.0)) / time_scale,
            *change_features,
        ],
        dtype=np.float32,
    )
