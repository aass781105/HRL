# High-Level Gate State Definition

This document defines the observation supplied to the upper-level PPO gate
agent. It describes the current implementation, not a proposed future state.

## 1. State Shape and Timing

The default high-level observation has 36 `float32` features:

```text
state = [s0, s1, ..., s35]
```

The state is assembled by `HLGateEnv._observe()` at the current simulation time
`t_now`, before the next high-level action is applied. The main implementation
is in:

- `model/hl_gate_state.py`
- `hl_gate_env.py`
- `hrl_orchestrator.py`

If `hl_use_ll_buffer_embedding=true`, an additional learned embedding is
appended:

```text
state_dim = 36 + hl_ll_buffer_embedding_dim
```

The default embedding dimension is 128. With the default configuration,
`hl_use_ll_buffer_embedding=false`, so the state dimension is 36.

The manual features are ordered by scope:

```text
s0-s9   Buffer pressure and buffer-machine interaction
s10-s17 WIP job and reorderable-operation pressure
s18-s23 Machine load and schedule capacity
s24-s27 Arrival, release cadence, and episode context
s28-s33 Buffer slack after accounting for the WIP machine tail
s34-s35 Average WIP machine-tail timing
```

### Common notation

| Symbol  | Definition                                                                                    |
| ------- | --------------------------------------------------------------------------------------------- |
| `t`   | Current simulation time,`t_now`.                                                            |
| `M`   | Number of machines.                                                                           |
| `S`   | Time scale,`mean_pt = (low + high) / 2`. With the default `low=1`, `high=99`, `S=50`. |
| `B`   | Current unreleased buffer,`orch.buffer`.                                                    |
| `R`   | Current schedule rows,`orch._last_full_rows`.                                               |
| `H`   | Idle-stat horizon,`max_m max(0, machine_free_time[m] - t)`.                                 |
| `R_j` | Rows in`R` belonging to job `j`.                                                          |
| `T_m` | Current schedule completion tail for machine`m`, represented by `machine_free_time[m]`.   |

All time-like state values divided by `S` use the current feature scaling in
the implementation. This is state feature scaling only; it does not change
the objective or the reward coefficients.

## 2. WIP Job and WIP Operation Definitions

The job-level WIP set is defined as:

```text
W_job(t) = { j in _last_jobs_snapshot
             | exists r in R_j such that start_r > t and end_r > t }
```

Therefore, a job is included when it is already in the schedule plan and has
at least one operation that has not started yet. This includes jobs that have
already started an earlier operation.

Included:

- Scheduled jobs with at least one not-yet-started operation.

Excluded:

- Jobs still in the current `buffer`.
- Jobs with no schedule rows.
- Jobs with no future schedule rows, including completed jobs.

`wip_job_count` is a job count, not an operation count. The state stores
`log1p(wip_job_count)`, not the raw count. The job-level slack and planned
tardiness features below use this set only.

For each WIP job, only its future schedule rows are counted in the workload:

```text
WIPRemainingWork(j) = sum(duration_r for r in W_op(t) and r.job = j)
```

The WIP slack used by the state is:

```text
WIPJobSlack(j) = due_j - t - WIPRemainingWork(j)
```

It is not the difference between the planned final operation end time and the
due date.

The operation-level reorderable scope is:

```text
W_op(t) = { r in R | start_r > t and end_r > t }
```

`W_op(t)` contains every currently scheduled operation that has not started.
It excludes buffer jobs because they do not have schedule rows. The state
exposes:

```text
WIP_Total_Remaining_Work = sum(duration_r for r in W_op(t))
WIP_OP_Count = len(W_op(t))
```

`WIP_Total_Remaining_Work` uses the duration in the current schedule row, or
`end - start` when a row has no explicit duration. It is the sum of the
operation workloads represented by `W_job(t)`.

## 3. Buffer Definition and Buffer Statistics

Buffer features use only jobs currently in `orch.buffer`. For each buffer job
`j`:

```text
work_j = job.meta["total_proc_time"]
```

If that metadata value is unavailable or non-positive, the implementation uses
the sum of `op.avg_proc_time` over the job's operations.

The buffer slack is:

```text
BufferSlack(j) = due_j - t - work_j
```

Negative slack means that the estimated work would finish after the due date
if it started at the current time.

The WIP-tail reference time is calculated for every machine, including machines
without future scheduled work:

```text
MachineTail(m) = max(t, machine_free_time[m])
WIPAvgMachineTail = mean(MachineTail(m) for m in all machines)
```

The current buffer jobs are not included in `machine_free_time`. A running
locked operation is included through its completion tail because it constrains
when new work can use that machine. If a machine has no remaining scheduled
work, its tail is `t`.

For each buffer job, the WIP-tail slack is:

```text
BufferSlack_WIPTail(j) = due_j - WIPAvgMachineTail - work_j
```

It uses the same `work_j` definition as `BufferSlack(j)`; only the reference
time changes from `t` to `WIPAvgMachineTail`.

If the buffer is empty, all buffer statistics are set to zero.

## 4. Machine Load and Idle Definitions

For each machine `m`, the remaining occupied tail is:

```text
rem_m = max(0, machine_free_time[m] - t)
```

The machine load features use the vector `rem_m`.

Idle statistics use all schedule rows whose intervals overlap the horizon
`[t, t + H]`. Rows are clipped to that interval, overlapping intervals on the
same machine are merged, and the gaps between merged intervals are measured.

For a gap `[a, b]`, the unweighted gap is:

```text
gap(a,b) = b - a
```

The weighted gap is:

```text
weighted_gap(a,b) = (b - a)
                    - ((b - t)^2 - (a - t)^2) / (2H)
```

The weighted form gives earlier idle time more influence than idle time near
the end of the horizon. Both idle measures are averaged over machines. If
`H <= 0`, both are zero.

## 5. Complete 36-Dimensional State Table

|   Index | Name                                     | Exact calculation                                                    | Range and meaning                                                                                                         |
| ------: | ---------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
|  `s0` | `buffer_log_size`                      | `log1p(len(B))`                                                    | `[0, +inf)`. Number of unreleased buffer jobs, compressed logarithmically.                                              |
|  `s1` | `buffer_negative_slack_ratio`          | `count(BufferSlack(j) < 0) / len(B)`                               | `[0,1]`. Fraction of buffer jobs currently estimated overdue.                                                           |
|  `s2` | `buffer_min_slack`                     | `min(BufferSlack(j)) / S`                                          | Can be negative. Most urgent buffer job by workload slack.                                                                |
|  `s3` | `buffer_avg_slack`                     | `mean(BufferSlack(j)) / S`                                         | Can be negative. Average buffer urgency.                                                                                  |
|  `s4` | `buffer_slack_std`                     | `std(BufferSlack(j)) / S`                                          | `[0, +inf)`. Dispersion of buffer urgency.                                                                              |
|  `s5` | `buffer_slack_q25`                     | `percentile(BufferSlack(j), 25) / S`                               | Can be negative. Lower-quartile buffer urgency.                                                                           |
|  `s6` | `buffer_negative_slack_sum`            | `sum(max(0, -BufferSlack(j))) / S`                                 | `[0, +inf)`. Total negative buffer slack.                                                                               |
|  `s7` | `buffer_total_work`                    | `sum(work_j) / S`                                                  | `[0, +inf)`. Total estimated processing work in the unreleased buffer.                                                  |
|  `s8` | `buffer_demand_max_share`              | `max(d_m)`                                                         | `0` with no valid buffer demand; otherwise normally `[1/M,1]`. Largest share of buffer machine demand on one machine. |
|  `s9` | `buffer_load_overlap`                  | `sum(d_m * l_m)`                                                   | `[0,1]`. Alignment between buffer demand concentration and currently loaded machines.                                   |
| `s10` | `wip_job_min_slack`                    | `min(WIPJobSlack(j)) / S` for `j in W_job(t)`                    | Can be negative. Most urgent WIP job with at least one future operation.                                                  |
| `s11` | `wip_job_avg_slack`                    | `mean(WIPJobSlack(j)) / S` for `j in W_job(t)`                   | Can be negative. Average slack of WIP jobs with future operations.                                                        |
| `s12` | `wip_job_tardy_ratio`                  | `count(j in W_job(t) and t > due_j) / len(W_job(t))`               | `[0,1]`. Fraction of WIP jobs whose due date has already passed. Zero when WIP is empty.                                |
| `s13` | `wip_job_slack_std`                    | `std(WIPJobSlack(j)) / S`                                          | `[0, +inf)`. Dispersion of WIP job urgency.                                                                             |
| `s14` | `wip_job_log_count`                    | `log1p(len(W_job(t)))`                                             | `[0, +inf)`. Number of WIP jobs with at least one future operation, compressed logarithmically.                         |
| `s15` | `wip_job_planned_td_density`           | `clip(wip_job_planned_td / (WIP_Total_Remaining_Work + 1), 0, 10)` | `[0,10]`. Planned tardiness of WIP jobs relative to all scheduled future work.                                          |
| `s16` | `wip_total_remaining_work`             | `sum(duration_r) / S` for `r in W_op(t)`                         | `[0, +inf)`. Total scheduled work in all not-yet-started operations.                                                    |
| `s17` | `wip_op_log_count`                     | `log1p(len(W_op(t)))`                                              | `[0, +inf)`. Number of scheduled, not-yet-started operations available for reordering.                                  |
| `s18` | `avg_machine_load`                     | `mean(rem_m) / S`                                                  | `[0, +inf)`. Average remaining occupied machine tail.                                                                   |
| `s19` | `min_machine_load`                     | `min(rem_m) / S`                                                   | `[0, +inf)`. Earliest machine availability relative to now.                                                             |
| `s20` | `machine_load_std`                     | `std(rem_m) / S`                                                   | `[0, +inf)`. Imbalance of remaining machine tails.                                                                      |
| `s21` | `machine_load_range`                   | `(max(rem_m) - min(rem_m)) / S`                                    | `[0, +inf)`. Difference between the most and least occupied machine tails.                                              |
| `s22` | `weighted_idle`                        | `weighted_idle_time / S`                                           | Non-negative. Earlier idle capacity within the load horizon is emphasized.                                                |
| `s23` | `unweighted_idle`                      | `unweighted_idle_time / S`                                         | Non-negative. Average idle time over the horizon without time weighting.                                                  |
| `s24` | `interarrival_scaled`                  | `(t - previous_arrival_time) / S`                                  | Normally non-negative. Time since the previous arrival event.                                                             |
| `s25` | `steps_since_last_release`             | `log1p(max(0, steps_since_last_release))`                          | `[0, +inf)`. Number of HOLD decisions since the last release, compressed logarithmically.                               |
| `s26` | `agent_release_density`                | `agent_release_count / max(5, decision_steps_elapsed)`             | Non-negative and not clipped. Release frequency relative to elapsed gate decision steps.                                  |
| `s27` | `is_last_step`                         | `1` if `events_done + 1 >= event_horizon`, else `0`            | `{0,1}`. Indicates the final gate decision step.                                                                        |
| `s28` | `buffer_wip_tail_negative_slack_ratio` | `count(BufferSlack_WIPTail(j) < 0) / len(B)`                       | `[0,1]`. Fraction of buffer jobs estimated overdue after accounting for average WIP machine tails.                      |
| `s29` | `buffer_wip_tail_min_slack`            | `min(BufferSlack_WIPTail(j)) / S`                                  | Can be negative. Most urgent buffer job under the WIP-tail reference.                                                     |
| `s30` | `buffer_wip_tail_avg_slack`            | `mean(BufferSlack_WIPTail(j)) / S`                                 | Can be negative. Average buffer slack under the WIP-tail reference.                                                       |
| `s31` | `buffer_wip_tail_slack_std`            | `std(BufferSlack_WIPTail(j)) / S`                                  | `[0, +inf)`. Dispersion of WIP-tail buffer slack.                                                                       |
| `s32` | `buffer_wip_tail_slack_q25`            | `percentile(BufferSlack_WIPTail(j), 25) / S`                       | Can be negative. Lower-quartile buffer slack under the WIP-tail reference.                                                |
| `s33` | `buffer_wip_tail_negative_slack_sum`   | `sum(max(0, -BufferSlack_WIPTail(j))) / S`                         | `[0, +inf)`. Total negative buffer slack after accounting for WIP machine tails.                                        |
| `s34` | `wip_avg_machine_last_completion_time` | `WIPAvgMachineTail / S`                                            | Non-negative after the simulation time origin. Average last completion time of all current-plan machine tails.            |
| `s35` | `wip_avg_machine_tail_gap`             | `(WIPAvgMachineTail - t) / S`                                      | `[0, +inf)`. Average scheduled WIP tail remaining from the current time.                                                |

## 6. Detailed Composite Feature Definitions

### 6.1 Planned tardiness density (`s15`)

For every `j in W_job(t)`, let:

```text
p_finish(j) = max(end in R_j)
WIP_Job_Planned_TD = sum(max(0, p_finish(j) - due_j))
WIP_Total_Remaining_Work = sum(duration_r for r in W_op(t))
```

The state feature is:

```text
s15 = clip(WIP_Job_Planned_TD / (WIP_Total_Remaining_Work + 1), 0, 10)
```

This is based on the current planned final end time. It is not the final
episode tardiness and it does not use the baseline schedule.

### 6.2 Buffer demand concentration and load overlap (`s8`, `s9`)

For each operation in the current buffer, the positive processing-time entries
in its machine-time row are treated as eligible machines. If an operation has
`c` eligible machines, machine `m` receives the demand contribution
`processing_time[m] / c`.

After summing all buffer operations:

```text
d_m = demand_m / sum(demand)
l_m = rem_m / sum(rem)
```

Then:

```text
s8 = max_m(d_m)
s9 = sum_m(d_m * l_m)
```

If there is no valid buffer demand, `s8` and `s9` are zero. If demand exists
but all machines have zero remaining load, `s9` is zero.

### 6.3 WIP-tail buffer slack (`s28`-`s35`)

The six buffer features use the same buffer job set and workload estimate as
`s1`-`s6`, but replace the reference time with `WIPAvgMachineTail`. Therefore,
when the average machine tail is later than `t`, these slack values become
smaller by exactly that tail gap before state scaling. When all machines are
idle, the WIP-tail slack equals the current-time buffer slack.

`s34` and `s35` expose the reference itself and its gap from the current time.
They are calculated from all machines, with idle machines contributing a tail
of `t`; this keeps the feature comparable across machine counts and avoids
letting the buffer alter its own reference.

## 7. Release and Decision Context Features

The following values are updated by `HLGateEnv`:

- `steps_since_last_release` is reset to zero whenever the gate releases and
  incremented on HOLD.
- `agent_release_count` increments whenever a release is executed. A forced
  final release at the episode horizon is also executed as a release action.
- `decision_steps_elapsed` is computed as
  `floor(events_done / max(1, hl_gate_decision_interval))`.
- `is_last_step` becomes one when the next event reaches the episode horizon.

These features describe the release cadence and episode position. They do not
directly describe the stability damage caused by the current action.

## 8. Optional Lower-Level Buffer Embedding

When enabled, the appended embedding is computed from the current buffer only.
The frozen lower-level PPO encoder receives a residual subproblem built from:

- Buffer job operation lengths and machine processing times.
- Due dates relative to the current time, `due_j - t`.
- Zero relative release times.

The global job and machine features from the frozen encoder are concatenated,
then padded with zeros or truncated to
`hl_ll_buffer_embedding_dim`. If the buffer is empty, the model cannot be
loaded, or embedding computation fails, the appended vector is all zeros.

The individual embedding coordinates do not have fixed human-readable
semantics or a documented finite range. `hl_ll_buffer_projection_dim` is the
projection size inside the upper PPO network; it does not change the raw state
dimension.

## 9. Features Deliberately Not in the State

The current 36-dimensional manual state does not directly contain:

- The current release's `Abs_Start_Time_Deviation`.
- The current release's pair flip count.
- The current release's machine change count.
- The current release stability cost or cumulative stability cost.
- The raw future machine queue order or explicit insertion-gap map.
- The future operation machine assignment concentration.

Those stability results are only known after applying a release action. Putting
the current post-release values into the pre-action state would leak the action
outcome. The current state instead gives the policy indirect information such
as buffer urgency, machine tails, idle capacity, WIP urgency, and buffer demand
concentration.

## 10. Source of Truth

The state order and formulas in this document must stay synchronized with:

- `model/hl_gate_state.py:calculate_hl_gate_state`
- `model/hl_gate_state.py:compute_buffer_slack_stats`
- `model/hl_gate_state.py:compute_wip_machine_tail_stats`
- `hl_gate_env.py:HLGateEnv._observe`
- `hl_gate_env.py:HLGateEnv._get_buffer_stats`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.compute_idle_stats`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.get_wip_job_stats`
