# High-Level Gate State Definition

This document defines the observation supplied to the upper-level PPO gate
agent. It describes the current implementation, not a proposed future state.

## 1. State Shape and Timing

The default manual observation has 34 `float32` coordinates (Base34). The
[State20 CurrentTime research baseline](HL_STATE_ABLATION_CANDIDATES.md)
uses 20 manual coordinates (`s0`–`s19`) with the optional lower-level buffer
embedding off. It projects the original State45 vector, whose full feature
order and formulas are retained in Section 5 for reference. The baseline
YAML selects State20 explicitly; the Base34 default is unchanged.

| Layout | Feature layout relative to its predecessor | Last-arrival flag index |
| --- | --- | --- |
| Base34 | None | `s25` |
| State35 | Historical single-event TD feature appended at `s34` | `s25` |
| State40 | Six due-date memory features appended at `s34`–`s39` | `s25` |
| State43 | State40 plus the three Greedy repair-candidate features at `s40`–`s42` | `s25` |
| State44 | State43 plus optimistic WIP negative slack inserted at `s14` | `s26` |
| State45 | State44 plus the WIP planned-TD gap inserted at `s15` | `s27` |
| State33 AblateP4 | State45 minus the 12 priority-4 coordinates | `s17` |
| State33 CurrentTime | State33 AblateP4 with scaled current simulation time replacing the absolute mean machine tail at `s18` | `s17` |
| State27 CurrentTime | State33 CurrentTime minus six screened coordinates; scaled current time at `s16` | `s15` |
| State20 CurrentTime | State27 CurrentTime minus seven more screened coordinates; scaled current time at `s11` | `s10` |

`hl_use_due_date_memory_state` enables the six memory features.
`hl_use_due_date_greedy_candidate_state` requires memory and appends three
candidate features. `hl_use_wip_optimistic_negative_slack_state` inserts the
optimistic bound after Base34 `s13`; `hl_use_wip_td_gap_state` requires that
bound and inserts the gap immediately after it. From Base34 `s14` onward, the
base coordinates shift by one in State44 and two in State45. If memory is off,
the legacy `hl_use_due_date_td_increase_state` appends only the nonnegative
net TD change of the due-date event(s) at the current decision, divided by `S`.

The state is assembled by `HLGateEnv._observe()` **after** admitting the current
arrival batch and applying any effective due-date changes at that timestamp,
but **before** executing the high-level action. An effective due-date event
can trigger a decision between arrivals. Arrivals not selected by the training
decision interval can be processed as HOLD; their jobs still enter the state
and arrival history for subsequent decisions. The action mask is separate from
the observation. Use `analysis/evaluate_hl_due_date.py` or
`analysis/compare_hl_due_date_smoke.py` to evaluate actual due-date events;
the arrival-only `hrl_main.py` entry point does not simulate them.

With `hl_use_ll_buffer_embedding=true`, the optional embedding is appended
after all manual features (128 dimensions by default; Section 8).
Match checkpoints by the feature schema, not only by vector width: the
historical 34-input tail-slack fraction and the current log count are not
interchangeable. Missing or shifted features are not silently padded.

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

The current Greedy buffer admission and tail-slack policy features share this reference:

```text
T_ref = max(t, min(finite machine_free_time over ALL machines))
TailSlack(j) = due_j - T_ref - work_j
```

Ignore nonfinite tails; use `t` if no finite tail exists. Include idle machines,
whose past tails are clamped to `t`. The reference does not depend on buffer
machine compatibility and is not an insertion-feasibility guarantee.

For the current configuration (`greedy_max_orders_per_release=5`), buffer
jobs are eligible only if `TailSlack(j) < 0`. Rank them by ascending tail slack
with stable buffer-order ties. When a marked scheduled repair candidate exists
(Section 6.7), it takes one of the five slots and at most four buffer jobs are
selected. Selection is made once before the batch is inserted. Without an
eligible buffer job or an eligible scheduled repair, Greedy is masked; it is
not assigned to HOLD or PPO. Terminal buffer clearing still uses full PPO.

The mask is applied to action logits before sampling or argmax. Training
stores the collection-time mask and reuses it for PPO log probability, ratio,
and entropy. For a due-date-only event with no buffer jobs, PPO additionally
requires at least one scheduled operation with `start >= t` and `end > t`.
Legacy `min_slack` and `min_tail_slack` selectors are available for historical
comparisons.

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

## 5. Complete State45 Observation

All indices are zero-based. A Base34 entry indicates the same feature and
calculation as in the default observation; `n/a` indicates an optional addition.
Rows are in **network input order**, not sorted by feature importance.
Unless otherwise specified, standard deviations use the population definition
(`ddof=0`). An empty buffer or WIP set gives zero for its aggregate statistics.

| State45 | Base34 | Feature | Calculation | Meaning |
| --- | --- | --- | --- | --- |
| `s0` | `s0` | `buffer_log_size` | `log1p(len(B))` | `[0, +inf)`. Number of unreleased buffer jobs, compressed logarithmically. |
| `s1` | `s1` | `buffer_negative_slack_ratio` | `count(BufferSlack(j) < 0) / len(B)` | [0,1]. Fraction with negative ordinary slack, even if started now. |
| `s2` | `s2` | `buffer_min_slack` | `min(BufferSlack(j)) / S` | Can be negative. Most urgent buffer job by workload slack. |
| `s3` | `s3` | `buffer_avg_slack` | `mean(BufferSlack(j)) / S` | Can be negative. Average buffer urgency. |
| `s4` | `s4` | `buffer_slack_std` | `std(BufferSlack(j)) / S` | `[0, +inf)`. Dispersion of buffer urgency. |
| `s5` | `s5` | `buffer_slack_q25` | `percentile(BufferSlack(j), 25) / S` | Can be negative. Lower-quartile buffer urgency. |
| `s6` | `s6` | `buffer_negative_slack_sum` | `sum(max(0, -BufferSlack(j))) / S` | `[0, +inf)`. Total negative buffer slack. |
| `s7` | `s7` | `buffer_total_work` | `sum(work_j) / S` | `[0, +inf)`. Total estimated processing work in the unreleased buffer. |
| `s8` | `s8` | `buffer_demand_max_share` | `max(d_m)` | `0` with no valid buffer demand; otherwise normally `[1/M,1]`. Largest share of buffer machine demand on one machine. |
| `s9` | `s9` | `buffer_load_overlap` | `sum(d_m * l_m)` | `[0,1]`. Alignment between buffer demand concentration and currently loaded machines. |
| `s10` | `s10` | `wip_job_min_slack` | `min(WIPJobSlack(j)) / S` for `j in W_job(t)` | Can be negative. Most urgent WIP job with at least one future operation. |
| `s11` | `s11` | `wip_job_avg_slack` | `mean(WIPJobSlack(j)) / S` for `j in W_job(t)` | Can be negative. Average slack of WIP jobs with future operations. |
| `s12` | `s12` | `wip_job_tardy_ratio` | `count(j in W_job(t) and t > due_j) / len(W_job(t))` | `[0,1]`. Fraction of WIP jobs whose due date has already passed. Zero when WIP is empty. |
| `s13` | `s13` | `wip_job_slack_std` | `std(WIPJobSlack(j)) / S` | `[0, +inf)`. Dispersion of WIP job urgency. |
| `s14` | n/a | `wip_optimistic_negative_slack_sum` | `sum(max(0, -OptimisticSlack(j))) / S` over `W_job(t)` | Optimistic tardiness lower bound ignoring machine queues (Section 6.5). |
| `s15` | n/a | WIP planned-TD gap | `max(0, WIP_Job_Planned_TD - WIP_Optimistic_TD) / S` | Potential TD headroom relative to an optimistic bound; not a forecast of PPO gain. |
| `s16` | `s14` | `wip_job_log_count` | `log1p(len(W_job(t)))` | `[0, +inf)`. Number of WIP jobs with at least one future operation, compressed logarithmically. |
| `s17` | `s15` | `wip_job_planned_td_density` | `clip(wip_job_planned_td / (WIP_Total_Remaining_Work + 1), 0, 10)` | `[0,10]`. Planned tardiness of WIP jobs relative to all scheduled future work. |
| `s18` | `s16` | `wip_total_remaining_work` | `sum(duration_r) / S` for `r in W_op(t)` | `[0, +inf)`. Total scheduled work in all not-yet-started operations. |
| `s19` | `s17` | `wip_op_log_count` | `log1p(len(W_op(t)))` | `[0, +inf)`. Number of scheduled, not-yet-started operations available for reordering. |
| `s20` | `s18` | `avg_machine_load` | `mean(rem_m) / S` | Average last-completion gap across machines; not a sum of processing durations. |
| `s21` | `s19` | `min_machine_load` | `min(rem_m) / S` | `[0, +inf)`. Earliest machine availability relative to now. |
| `s22` | `s20` | `machine_load_std` | `std(rem_m) / S` | `[0, +inf)`. Imbalance of remaining machine tails. |
| `s23` | `s21` | `machine_load_range` | `(max(rem_m) - min(rem_m)) / S` | `[0, +inf)`. Difference between the most and least occupied machine tails. |
| `s24` | `s22` | `weighted_idle` | `weighted_idle_time / S` | Non-negative. Earlier idle capacity within the load horizon is emphasized. |
| `s25` | `s23` | `unweighted_idle` | `unweighted_idle_time / S` | Non-negative. Average idle time over the horizon without time weighting. |
| `s26` | `s24` | `interarrival_scaled` | `(t - previous_arrival_time) / S` | Elapsed time from the preceding arrival; at a due-only event, time since that last arrival. |
| `s27` | `s25` | `is_last_step` | `1` if an arrival is pending and `events_done + 1 >= event_horizon`, else `0` | Final-arrival flag; it is not triggered by a due-only event. |
| `s28` | `s26` | `wip_avg_machine_last_completion_time` | `WIPAvgMachineTail / S` | Non-negative. Average last completion time of all current-plan machine tails. |
| `s29` | `s27` | `wip_avg_machine_tail_gap` | `(WIPAvgMachineTail - t) / S` | `[0, +inf)`. Average scheduled machine tail remaining from now. |
| `s30` | `s28` | `cumulative_arrival_event_rate` | `N_arrival / (t - t0) * S` | Arrival events per `S` time units since simulation start; zero when elapsed time is zero. |
| `s31` | `s29` | `cumulative_arrival_mean_jobs` | `N_jobs / N_arrival` | Average jobs per observed dynamic arrival event; zero before any events. |
| `s32` | `s30` | `cumulative_arrival_slack_mean` | `mean(slack_at_arrival_j) / S` | Average ordinary slack frozen at each job's arrival, with equal weight per job. |
| `s33` | `s31` | `cumulative_arrival_slack_std` | `std(slack_at_arrival_j, ddof=0) / S` | Population standard deviation across all dynamically arrived jobs. |
| `s34` | `s32` | `buffer_tail_negative_slack_log_count` | `log1p(count(TailSlack(j) < 0))` | `[0,+inf)`. Number of strictly negative earliest-tail-slack buffer jobs, compressed logarithmically; zero for an empty buffer. |
| `s35` | `s33` | `buffer_tail_negative_slack_sum` | `sum(max(0, -TailSlack(j))) / S` | `[0,+inf)`. Total negative earliest-tail slack over all buffer jobs, not just five candidates. |
| `s36` | n/a | Pending due-date TD increase | `sum(saved_positive_due_TD(j)) / S` for pending and currently movable jobs | Tracks the TD increase created at the time of the change, not the current total TD. |
| `s37` | n/a | Latest pending changed job position | `1` in buffer; `-1` in the schedule; `0` if no valid latest job | Position of the single latest tag, not the worst job. |
| `s38` | n/a | Latest changed job slack | Buffer: `TailSlack(j) / S`. Scheduled: `(due_j - max(end in R_j)) / S` | Recomputed at each observation from the current dates and schedule. |
| `s39` | n/a | Latest changed job reorderable operation count | All operations in buffer; scheduled operations with `start >= t` | Raw count, not normalized. |
| `s40` | n/a | Latest changed job reorderable work | Buffer: `work_j / S`. Scheduled: sum of the eligible operations' average eligible-machine processing times, divided by `S` | For a scheduled job, includes only operations with `start >= t`. |
| `s41` | n/a | Latest signed due-date shift | `(new_due - old_due) / S` | Advance is negative; delay is positive. |
| `s42` | n/a | Greedy repair candidate planned TD | `max(0, max(end in R_j) - due_j) / S` for the selected candidate | Describes the actual priority candidate before trial insertion, not necessarily the latest changed job. |
| `s43` | n/a | Greedy repair candidate optimistic slack | `OptimisticSlack(j) / S` for that candidate | Ignores queues and uses fastest eligible processing times (Section 6.5). |
| `s44` | n/a | Greedy repair candidate movable work | `sum(end - start for candidate rows with start >= t) / S` | Uses durations in the current schedule, not the average eligible-machine times used by `s40`. |

## 6. Detailed Composite Feature Definitions

### 6.1 Planned tardiness density (State45 `s17`, Base34 `s15`)

For every `j in W_job(t)`, let:

```text
p_finish(j) = max(end in R_j)
WIP_Job_Planned_TD = sum(max(0, p_finish(j) - due_j))
WIP_Total_Remaining_Work = sum(duration_r for r in W_op(t))
```

The state feature is:

```text
planned_td_density = clip(WIP_Job_Planned_TD / (WIP_Total_Remaining_Work + 1), 0, 10)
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

### 6.3 WIP machine-tail timing (State45 `s28`–`s29`, Base34 `s26`–`s27`)

These two coordinates expose the average machine tail and its gap from the current time.
They are calculated from all machines, with idle machines contributing a tail
of `t`; this keeps the feature comparable across machine counts and avoids
letting the buffer alter its own reference.

### 6.4 Negative earliest-tail slack (State45 `s34`–`s35`, Base34 `s32`–`s33`)

Use every job in the current pre-action buffer, including the current arrival
batch, with `TailSlack(j)` from Section 3. Count jobs whose tail slack is strictly
negative, then apply the natural logarithm `log1p(count)`. Do not divide
by the buffer size or cap this count at five. A job with tail slack exactly zero
is excluded. The negative total sums positive deficit magnitudes and retains
its existing time scaling. Both are zero for an empty buffer.

The count and total include jobs beyond Greedy's five-job admission limit.
The total is a time quantity, divided by `S` for policy input only. No trial
insertion, future arrival information, OP1 probe, or post-action result is used.

Raw CSV columns are `Raw_Buffer_Tail_NegSlack_Count`,
`Raw_Buffer_Tail_NegSlack_Sum`, and `Raw_Tail_Slack_Reference_Time`.
Agent CSV columns are `Log_Buffer_Tail_NegSlack_Count` and
`Norm_Buffer_Tail_NegSlack_Sum`. STEP logs export `Buffer_Tail_NegSlack_Count`
as an integer (without log transformation), the raw total,
`Tail_Slack_Reference_Time`, and pre-action `Greedy_Available` mask flag.
Candidate OP1 slack is no longer calculated or exported by these policy paths;
the standalone helper remains available for historical diagnostic scripts.

### 6.5 Optimistic WIP tardiness and TD gap (State45 `s14`–`s15`)

For a scheduled job, lock the operations that start strictly before the
decision time. Let `ready_j` be the maximum of `t`, the job arrival and ready
times, and the end times of its locked operations. For the remaining scheduled
operations with `start >= t`, sum the fastest positive processing time among
each operation's eligible machines:

```text
OptimisticSlack(j) = due_j - (ready_j + sum(fastest_eligible_time for each movable op))
WIP_Optimistic_TD = sum(max(0, -OptimisticSlack(j)) for j in W_job(t))
WIP_TD_Gap = max(0, WIP_Job_Planned_TD - WIP_Optimistic_TD)
```

The bound and planned TD use the same WIP job population. The WIP population
and ordinary WIP workload use future rows with `start > t` and `end > t`
(Section 2). Once a job is in that population, the optimistic calculation
also treats rows with `start == t` as movable, consistent with freezing only
starts strictly before `t`. Ignoring queues makes this an optimistic estimate,
not a feasible schedule or a guarantee that PPO can recover the gap.

### 6.6 Due-date memory (State45 `s36`–`s41`)

- On each applied change, save the positive immediate TD increment (zero for a
  delay or a buffer job without a plan), the signed date shift, and the job
  as the latest tag. Later observations sum only the saved increments of
  pending jobs that are still in the buffer or have a scheduled row with
  `start >= t`. A nonmovable job can remain tagged until completion but no
  longer contributes to the sum.
- HOLD and arrivals do not clear pending changes. A newly applied change
  replaces the latest slot, without deleting older pending tags. Completion
  removes the corresponding tag. A full PPO dispatch that actually replans
  operations clears all tags. Greedy removes tags for released buffer jobs
  and for a scheduled job whose repair was attempted, even if the trial
  insertion is rejected.
- If the latest tag is removed, the five latest-job coordinates become zero
  without falling back to an older tag. Older pending jobs remain available
  for the sum or the separate Greedy candidate search if eligible. Clearing
  a tag does not reverse a due-date change or allow a second change to the job.

### 6.7 Scheduled Greedy repair candidate (State45 `s42`–`s44`)

Among all pending **scheduled** jobs with positive planned TD and at least one
row starting at or after `t`, choose the one with the largest planned TD under
current dates; ties use the most recent change. Buffer jobs are not selected by
this candidate search and get no priority from their tags. If there is no
eligible scheduled candidate, all three coordinates are zero. A buffer-only
Greedy action can still be available. The features do not run a trial insertion:
the scheduled repair is accepted at dispatch only if it changes the job plan
and improves the release OBJ under the current dates.

## 7. Arrival and Episode Context Features

`interarrival_scaled` is State45 `s26` (Base34 `s24`).
`is_last_step` is State45 `s27` (Base34 `s25`); it marks the last pending
arrival, not the last due-date event. Use `get_hl_is_last_step_index(config)`
rather than a fixed position when changing schemas.

Release density and steps since the last release are not supplied to the
policy; their internal counters are for simulation bookkeeping.

### 7.1 Cumulative arrival history (State45 `s30`–`s33`, Base34 `s28`–`s31`)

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

The current State45 observation does not directly contain:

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

## 10. Notes for Feature Ablation

See the [state ablation checklist](HL_STATE_ABLATION_CHECKLIST.md) for the
reconstruction, fixed-Actor, and same-state replay procedure.

- `avg_machine_load` (State45 `s20`) and `wip_avg_machine_tail_gap`
  (State45 `s29`) are algebraically equal when the machine-tail vector has
  all `M` finite entries. Also, `s28 = t / S + s29` in that case. These are
  direct redundancy checks, not evidence that removing either feature
  preserves policy performance.
- The memory coordinates and the Greedy candidate block have different
  activation conditions. A zero in `s36` means no positive stored increment
  remains eligible, not necessarily the absence of a change or a candidate.
  A zero in `s42` means no eligible scheduled repair candidate.
- For a sparsity report, count pre-action decision observations, then
  stratify by scenario, arrival versus due-date event, and candidate
  availability. Separate structural zeros from legitimate zero-valued
  numerical measurements. Keep the action mask unchanged when comparing
  feature groups, and retrain each layout rather than treating an existing
  checkpoint as compatible.

## 11. Source of Truth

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
- `model/hl_gate_state.py:get_hl_manual_state_dim`, `get_hl_manual_state_schema`, and `get_hl_is_last_step_index`
- `due_date_events.py:DueDateStateMemory`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator.greedy_due_date_repair_state`
- `hrl_orchestrator.py:GlobalTimelineOrchestrator._optimistic_processing_slack`
- `hl_gate_env.py:HLGateEnv.get_action_mask` and `get_hl_action_mask`
