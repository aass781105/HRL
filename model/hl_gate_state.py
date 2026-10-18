import numpy as np

HL_GATE_STATE_DIM = 36
HL_LL_BUFFER_EMBED_DIM = 128
# Index of the explicit episode-position flag in the manual state vector.
HL_IS_LAST_STEP_INDEX = 27


def get_hl_gate_state_dim(config=None) -> int:
    """Return the actual high-level observation dimension for the active config."""
    if config is not None and bool(getattr(config, "hl_use_ll_buffer_embedding", False)):
        return HL_GATE_STATE_DIM + int(getattr(config, "hl_ll_buffer_embedding_dim", HL_LL_BUFFER_EMBED_DIM))
    return HL_GATE_STATE_DIM


def compute_buffer_slack_stats(buffer_jobs, due_dates=None, reference_time: float = 0.0):
    """Aggregate buffer slack using the supplied reference time."""
    jobs = list(buffer_jobs or [])
    empty = {
        "negative_slack_ratio": 0.0,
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
        "min_slack": float(np.min(values)),
        "max_slack": float(np.max(values)),
        "avg_slack": float(np.mean(values)),
        "slack_std": float(np.std(values)),
        "slack_q25": float(np.percentile(values, 25)),
        "negative_slack_sum": float(negative_slack_sum),
        "total_work": float(total_work),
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
    """Use the average clamped machine tail for observation slack in both paths."""
    return compute_buffer_slack_stats(
        buffer_jobs,
        due_dates,
        reference_time=wip_machine_tail_stats["avg_machine_last_completion_time"],
    )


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
    steps_since_last_release: int = 0,
    release_count_so_far: int = 0,
    decision_steps_elapsed: int = 0,
    is_last_step: bool = False,
    buffer_jobs=None,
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
    buf_tail_neg = buf_tail_min = buf_tail_avg = buf_tail_std = 0.0
    buf_tail_q25 = buf_tail_neg_sum = 0.0
    w_min = w_avg = w_rat = c_log = w_std = w_cnt = w_total_rem = 0.0
    w_op_cnt = 0.0
    wip_avg_machine_tail = wip_avg_machine_tail_gap = 0.0

    if buffer_stats:
        buf_neg = float(buffer_stats.get("buffer_neg_slack_ratio", 0.0))
        buf_min = float(buffer_stats.get("min_slack", 0.0)) / time_scale
        buf_avg = float(buffer_stats.get("avg_slack", 0.0)) / time_scale
        buf_std = float(buffer_stats.get("slack_std", 0.0)) / time_scale
        buf_q25 = float(buffer_stats.get("slack_q25", 0.0)) / time_scale
        buf_neg_sum = float(buffer_stats.get("neg_slack_sum", 0.0)) / time_scale
        buf_total_work = float(buffer_stats.get("total_work", 0.0)) / time_scale
        buf_tail_neg = float(
            buffer_stats.get("buffer_wip_tail_negative_slack_ratio", 0.0)
        )
        buf_tail_min = float(
            buffer_stats.get("buffer_wip_tail_min_slack", 0.0)
        ) / time_scale
        buf_tail_avg = float(
            buffer_stats.get("buffer_wip_tail_avg_slack", 0.0)
        ) / time_scale
        buf_tail_std = float(
            buffer_stats.get("buffer_wip_tail_slack_std", 0.0)
        ) / time_scale
        buf_tail_q25 = float(
            buffer_stats.get("buffer_wip_tail_slack_q25", 0.0)
        ) / time_scale
        buf_tail_neg_sum = float(
            buffer_stats.get("buffer_wip_tail_negative_slack_sum", 0.0)
        ) / time_scale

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

    o18 = float(inter_arrival_scaled)
    o19 = float(np.log1p(max(0, int(steps_since_last_release))))
    decision_den = max(5.0, float(max(0, int(decision_steps_elapsed))))
    o20 = float(max(0, int(release_count_so_far)) / decision_den)
    o21, o22 = _buffer_machine_demand_stats(buffer_jobs, mft_abs, t_now, n_machines)
    o23 = float(1.0 if bool(is_last_step) else 0.0)

    return np.array(
        [
            # Buffer: size, urgency, demand concentration, and load overlap.
            o0, buf_neg, buf_min, buf_avg, buf_std, buf_q25,
            buf_neg_sum, buf_total_work, o21, o22,
            # WIP: job urgency, work, and reorderable operation count.
            w_min, w_avg, w_rat, w_std, w_cnt, c_log, w_total_rem, w_op_log_count,
            # Machine and schedule capacity.
            o1, o2, o10, o15, o3, o17,
            # Arrival, release cadence, and episode position.
            o18, o19, o20, o23,
            # Buffer slack after accounting for the WIP machine tail.
            buf_tail_neg, buf_tail_min, buf_tail_avg, buf_tail_std,
            buf_tail_q25, buf_tail_neg_sum,
            # WIP machine-tail timing.
            wip_avg_machine_tail, wip_avg_machine_tail_gap,
        ],
        dtype=np.float32,
    )
