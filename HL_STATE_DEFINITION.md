# High-Level Gate State Definition

This document defines the observation supplied to the upper-level PPO gate
agent. It describes the current implementation, not a proposed future state.

## 1. State Shape and Timing

The default high-level observation has 34 `float32` features:

```text
state = [s0, s1, ..., s33]
```

The due-date experiment YAMLs enable `hl_use_due_date_memory_state`. This
adds six features after the unchanged base vector:

| Index | Feature | Definition |
| --- | --- | --- |
| `s34` | Pending due-date TD increase | Sum of positive pre-action TD changes for pending jobs that can still be moved, divided by `S`. A scheduled job drops out once it has no unstarted operation. A delay or a buffer job without a planned completion contributes zero. |
| `s35` | Latest pending changed job position | `1` for buffer, `-1` for scheduled, `0` when the latest changed job is no longer tracked. |
| `s36` | Latest changed job slack | In buffer, earliest-tail slack with the new due date. If scheduled, new due date minus current planned job completion. Divided by `S`. |
| `s37` | Latest changed job reorderable operations | All operations in buffer; if scheduled, only operations with start time at or after the decision time. |
| `s38` | Latest changed job reorderable work | Sum of average eligible-machine processing times of those operations, divided by `S`. |
| `s39` | Signed due-date shift | New due date minus old due date, divided by `S`. An advance is negative; a delay is positive. |

HOLD and arrivals preserve the memory. Completion removes the corresponding
job. Greedy removes tags from buffer jobs it schedules and from a scheduled
job it tries to repair, even when the trial plan is rejected.
A full PPO dispatch that actually replans operations clears all
pending jobs. When the latest changed job is removed, `s35` through `s39`
become zero; older jobs keep their tags and may still contribute to `s34`.
Greedy can select from those tags even when the latest slot is empty. It
reserves at most one of its five slots for a tagged scheduled job that is
projected late and has an unstarted operation. Buffer jobs follow the ordinary
tail-slack rule with their current due dates, without priority from their tags.
Among eligible scheduled jobs, Greedy picks
the largest projected tardiness under the new due dates (most recent change
first on ties). A scheduled repair is accepted only if it
changes that job's plan and improves the release OBJ under the current dates.
None of these rules
undo a new due date or make a job eligible for a second change.

For 35-feature checkpoints, `hl_use_due_date_td_increase_state=true` retains
the old single-event TD feature when the memory option is disabled.

The state is assembled by `HLGateEnv._observe()` at the current simulation time
`t_now`, before the next high-level action is applied. The main implementation
is in:

- `model/hl_gate_state.py`
- `hl_gate_env.py`
- `hrl_orchestrator.py`

If `hl_use_ll_buffer_embedding=true`, an additional learned embedding is
appended:

```text
state_dim = manual_state_dim + hl_ll_buffer_embedding_dim
```

The default embedding dimension is 128. With the default configuration,
`hl_use_ll_buffer_embedding=false`, so the state dimension is 34.
The two release-cadence features (`agent_release_density`,
`steps_since_last_release`) and candidate OP1 slack are not policy inputs.
Four cumulative arrival-history features are preserved. Only log negative count
and negative total are supplied for tail slack, using the earliest machine
tail rather than the historical average-tail reference.
The current `s32` uses `log1p(count)`, not the historical negative fraction.
Old 34-input checkpoints trained with the fraction have different feature semantics
and must not be reused unchanged, despite their matching input dimension.
Existing 28-input, 30-input, 32-input, 33-input, or 36-input upper-level checkpoints require
retraining. No padding or silent adaptation of old weights is performed.

The manual features are ordered by scope:

```text
s0-s9   Buffer pressure and buffer-machine interaction
s10-s17 WIP job and reorderable-operation pressure
s18-s23 Machine load and schedule capacity
s24-s25 Arrival timing and episode context
s26-s27 Average WIP machine-tail timing
s28-s31 Cumulative observed arrival frequency, batch size, and arrival slack
s32-s33 All-buffer log negative earliest-tail-slack count and negative total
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

The current Greedy admission and tail-slack policy features share this reference:

```text
T_ref = max(t, min(finite machine_free_time over ALL machines))
TailSlack(j) = due_j - T_ref - work_j
```

Ignore nonfinite tails; use `t` if no finite tail exists. Include idle machines,
whose past tails are clamped to `t`. The reference does not depend on buffer
machine compatibility and is not an insertion-feasibility guarantee.

Greedy admits only `TailSlack(j) < 0`, sorted ascending with stable buffer-order
ties. The current configuration sets `greedy_max_orders_per_release=5`.
Select up to five jobs once before inserting the batch; do not recompute the
admission set between insertions. Zero slack is not eligible. If no jobs are
eligible, mask Greedy before sampling or argmax. Do not reinterpret a selected
Greedy action as HOLD or PPO. Terminal buffer clearing still uses full PPO and
never bypasses Greedy's admission rule.

Training stores the collection-time mask and reuses it for PPO log probability,
ratio, and entropy calculations. Validation and HRL_MAIN use the same selector
and mask. Explicit legacy `min_slack` / `min_tail_slack` selectors remain for
historical comparisons, not the new tail-negative-five training configuration.
The insertion/local-search algorithm itself is unchanged.

Historical diagnostic CSVs may report average-tail slack:

```text
BufferSlack_WIPTail(j) = due_j - WIPAvgMachineTail - work_j
```

These historical average-tail values are not the new earliest-tail features.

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

## 5. Complete 34-Dimensional State Table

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
| `s25` | `is_last_step` | `1` if `events_done + 1 >= event_horizon`, else `0` | `{0,1}`. Indicates the final gate decision step. |
| `s26` | `wip_avg_machine_last_completion_time` | `WIPAvgMachineTail / S` | Non-negative. Average last completion time of all current-plan machine tails. |
| `s27` | `wip_avg_machine_tail_gap` | `(WIPAvgMachineTail - t) / S` | `[0, +inf)`. Average scheduled machine tail remaining from now. |
| `s28` | `cumulative_arrival_event_rate` | `N_arrival / (t - t0) * S` | Arrival events per `S` time units since simulation start; zero when elapsed time is zero. |
| `s29` | `cumulative_arrival_mean_jobs` | `N_jobs / N_arrival` | Average jobs per observed dynamic arrival event; zero before any events. |
| `s30` | `cumulative_arrival_slack_mean` | `mean(slack_at_arrival_j) / S` | Average ordinary slack frozen at each job's arrival, with equal weight per job. |
| `s31` | `cumulative_arrival_slack_std` | `std(slack_at_arrival_j, ddof=0) / S` | Population standard deviation across all dynamically arrived jobs. |
| `s32` | `buffer_tail_negative_slack_log_count` | `log1p(count(TailSlack(j) < 0))` | `[0,+inf)`. Number of strictly negative earliest-tail-slack buffer jobs, compressed logarithmically; zero for an empty buffer. |
| `s33` | `buffer_tail_negative_slack_sum` | `sum(max(0, -TailSlack(j))) / S` | `[0,+inf)`. Total negative earliest-tail slack over all buffer jobs, not just five candidates. |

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

### 6.3 WIP machine-tail timing (`s26`-`s27`)

`s26` and `s27` expose the average machine tail and its gap from the current time.
They are calculated from all machines, with idle machines contributing a tail
of `t`; this keeps the feature comparable across machine counts and avoids
letting the buffer alter its own reference.

### 6.4 Negative earliest-tail slack (`s32`-`s33`)

Use every job in the current pre-action buffer, including the current arrival
batch, with `TailSlack(j)` from Section 3. Count jobs whose tail slack is strictly
negative, then apply the natural logarithm `log1p(count)` for `s32`. Do not divide
by the buffer size or cap this count at five. A job with tail slack exactly zero
is excluded. The negative total sums positive deficit magnitudes and retains
its existing time scaling. Both are zero for an empty buffer.

The ratio and total include jobs beyond Greedy's five-job admission limit.
The total is a time quantity, divided by `S` for policy input only. No trial
insertion, future arrival information, OP1 probe, or post-action result is used.
The first 32 state coordinates and their scaling are unchanged.

Raw CSV columns are `Raw_Buffer_Tail_NegSlack_Count`,
`Raw_Buffer_Tail_NegSlack_Sum`, and `Raw_Tail_Slack_Reference_Time`.
Agent CSV columns are `Log_Buffer_Tail_NegSlack_Count` and
`Norm_Buffer_Tail_NegSlack_Sum`. STEP logs export `Buffer_Tail_NegSlack_Count`
as an integer (without log transformation), the raw total,
`Tail_Slack_Reference_Time`, and pre-action `Greedy_Available` mask flag.
Candidate OP1 slack is no longer calculated or exported by these policy paths;
the standalone helper remains available for historical diagnostic scripts.

## 7. Arrival and Episode Context Features

`interarrival_scaled` (`s24`) describes the elapsed time since the previous
arrival. `is_last_step` (`s25`) becomes one when the next event reaches the
episode horizon. Training reads the explicit flag at index 25, not the final
coordinate (machine-tail timing or an optional appended embedding).

Release-density and steps-since-release features are no longer supplied to the
policy. Internal release counts and step counters remain available for normal
simulation bookkeeping and statistics; they do not affect the state vector.

### 7.1 Cumulative arrival history (`s28`-`s31`)

The expanding window starts at simulation time `t0=0` and includes every
dynamic arrival event up to and including the current pre-action arrival.
It is not a rolling last-K window and is not reset by HOLD or release.
Episode reset clears it, even when training reuses the same problem instance.
Histories are independent across vector environments and logical slots.

Initial scheduled jobs are excluded. An arrival event with no jobs counts in
`N_arrival` but not `N_jobs`. Training also counts arrival events automatically
processed as HOLD between policy decisions when the decision interval exceeds
one. No future arrivals or configured scenario arrival rates are used.

For each new job, at its actual arrival event:

```text
slack_at_arrival_j = due_j - t_arrival_j - work_j
```

The workload estimate is the same as ordinary buffer slack in Section 3.
These observations are frozen; subsequent waiting, release, rescheduling, or
changes in buffer membership do not change the historical slack samples.
Mean and population variance are maintained by merging batch moments, weighted
by the number of jobs per batch, rather than averaging batch statistics.
Before any jobs have arrived, mean slack and standard deviation are zero.

Raw diagnostic CSVs store the unscaled rate (events per simulation time unit),
average jobs per event, slack mean, and slack standard deviation. The policy
scales rate by `S`, leaves average job count unscaled, and divides slack time
features by `S`, consistent with other time-like state features.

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

The current 34-dimensional manual state does not directly contain:

- The current release's `Abs_Start_Time_Deviation`.
- The current release's pair flip count.
- The current release's machine change count.
- The current release stability cost or cumulative stability cost.
- The raw future machine queue order or explicit insertion-gap map.
- The future operation machine assignment concentration.
- Tail-slack minimum, mean, standard deviation, or Q25. Only the earliest-tail
  log negative count and negative total are included.
- Candidate OP1 insertion slack, removed from the observation and its runtime probe.
- Release density or steps since the last release, removed from the observation.

Those stability results are only known after applying a release action. Putting
the current post-release values into the pre-action state would leak the action
outcome. The current state instead gives the policy indirect information such
as buffer urgency, machine tails, idle capacity, WIP urgency, and buffer demand
concentration.

## 10. Source of Truth

The state order and formulas in this document must stay synchronized with:

- `model/hl_gate_state.py:calculate_hl_gate_state`
- `model/hl_gate_state.py:compute_buffer_slack_stats`
- `model/hl_gate_state.py:earliest_machine_free_time`
- `model/hl_gate_state.py:compute_buffer_tail_slack_stats`
- `model/hl_gate_state.py:CumulativeArrivalStats`
- `model/hl_gate_state.py:compute_wip_machine_tail_stats`
- `hl_gate_env.py:HLGateEnv._observe`
- `hl_gate_env.py:HLGateEnv._get_buffer_stats`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.compute_idle_stats`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.get_wip_job_stats`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.greedy_buffer_candidates`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.get_buffer_tail_slack_stats`
- `hl_gate_env.py:get_hl_action_mask`
