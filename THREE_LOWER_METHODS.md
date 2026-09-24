# High-Level PPO Action Modes

The high-level controller supports two action spaces. Select exactly one with
`hl_action_mode`; the PPO network dimension, action mapping, dispatch, logs,
and checkpoint loading all follow the same setting.

## Mode 1: `lower_methods`

This is the three-lower-method action space:

| Action | Label | Meaning |
| ---: | --- | --- |
| 0 | `HOLD` | Keep the current schedule and buffer unchanged. |
| 1 | `PPO` | Full PPO reschedule from the current event time. |
| 2 | `Greedy` | Inserts at most five buffer jobs whose configured tail-reference slack is strictly negative. |
| 3 | `App` | PPO append using the configured append anchor and buffer selection rules. |

### Greedy Release Contract

Every training, validation, and dynamic-test call uses the same selector in
`GlobalTimelineOrchestrator`:

```text
tail_reference = now + hl_tail_slack_makespan_ratio
                * max(0, current_plan_makespan - now)
tail_slack(job) = due_date(job) - tail_reference - remaining_work(job)
```

For a buffered job, `remaining_work` uses its positive `meta.total_proc_time`;
if that value is unavailable, it falls back to the sum of the operation-level
average processing times. The tail-reference ratio is
`hl_tail_slack_makespan_ratio` (default `0.75`) over the plan segment after
the current time.

Only jobs with `tail_slack < 0` are eligible. Eligible jobs are ordered from
most negative slack upward, and no more than five whole jobs are inserted in
one Greedy call. Zero- and positive-slack jobs remain in the buffer. The
`select_buffer=False` option cannot bypass this Greedy contract; terminal
cleanup is a separate safe-append operation that places all residual jobs.

This release-selection slack is distinct from the `Buffer_WIP_Tail_*` state
features, which use average machine-tail completion as their reference. A
learned high-level policy may still choose the Greedy action when no eligible
job exists; in that case Greedy inserts no new job.

## Mode 2: `ppo_anchor_methods`

This is the four-anchor PPO action space:

| Action | Label | Meaning |
| ---: | --- | --- |
| 0 | `HOLD` | Keep the current schedule and buffer unchanged. |
| 1 | `PPO_00` | Full PPO reschedule from the current event time. |
| 2 | `PPO_30` | Preserve the prefix before 30% of the current plan makespan, then PPO-reschedule the suffix. |
| 3 | `PPO_60` | Preserve the prefix before 60% of the current plan makespan, then PPO-reschedule the suffix. |
| 4 | `PPO_90` | Preserve the prefix before 90% of the current plan makespan, then PPO-reschedule the suffix. |

Both modes use one high-level PPO policy. In `ppo_anchor_methods`, the four
non-HOLD actions are not four independent high-level policies. They are four
outputs of the same actor and all use the same frozen lower-level
`referencePPO` scheduler.

## Activation

Use the desired action mode in YAML:

```text
# HOLD/PPO/Greedy/App, action dimension 4
hl_action_mode: lower_methods

# HOLD/PPO_00/PPO_30/PPO_60/PPO_90, action dimension 5
hl_action_mode: ppo_anchor_methods

python train_hl_ppo_gate.py --config yaml_config/HLPPO_smoke_3scenarios_fixed100.yml
```

The checkpoint in `hl_ppo_model_path` must have the matching action dimension.
A terminal `HOLD` is converted to action 1, which means full `PPO` in
`lower_methods` and `PPO_00` in `ppo_anchor_methods`. Between decision events,
`hl_gate_decision_interval > 1` inserts automatic HOLD steps; these steps do
not create a lower-level reschedule.

## Anchor Contract

In `ppo_anchor_methods`, at release time `t_e`, the orchestrator computes the
current plan makespan before inserting the new buffer jobs. For anchor ratio
`r`, the absolute reschedule floor is:

```text
floor = max(t_e, current_plan_makespan * r)
```

`PPO_00` uses `r = 0.00` and therefore performs the original full PPO
reschedule. The other actions lock every existing operation with
`start < floor`, slice old jobs at the floor, and send the remaining old
operations plus the new jobs to PPO. The lower-level PPO may change machine
assignments and queue order only inside that reschedulable suffix. Existing
operation IDs, absolute times, precedence, eligibility, and locked rows are
validated before the result is committed.

The anchor ratio is part of the selected action. There is no global YAML
anchor ratio and no separate training run for each anchor. The
`lower_methods` mode does not use anchor action labels; it dispatches the
configured PPO, greedy insertion, and append implementations directly.

## Reward And Objective

The high-level reward is composed of the configured TD, stability, buffer, and
terminal makespan terms. Release-level stability cost uses the same raw metrics
as the objective:

```text
StabilityCost = 0.001 * AbsStartTimeDeviation
              + 0.1   * Flip
              + 1.0   * MachineChange
```

The current raw objective is:

```text
OBJ = 0.5 * Makespan
    + 0.5 * TotalTardiness
    + 0.001 * AbsStartTimeDeviation
    + 0.1 * Flip
    + 1.0 * MachineChange
```

HOLD contributes no release-level stability cost. Each PPO anchor computes the
same three stability metrics after its own reschedule, so the high-level PPO
can learn the trade-off between TD improvement and reschedule disruption.

## Checkpoints And Logs

Checkpoints must be trained with the selected action mode. Four-action
`HOLD/PPO/Greedy/Append` checkpoints are compatible only with
`lower_methods`; five-action anchor checkpoints are compatible only with
`ppo_anchor_methods`. Training logs and CSV action counts use the selected
labels, for example:

```text
# lower_methods
HOLD_Count, PPO_Count, Greedy_Count, App_Count

# ppo_anchor_methods
HOLD_Count, PPO_00_Count, PPO_30_Count, PPO_60_Count, PPO_90_Count
```

The release log records the selected lower method or anchor label and the
per-release TD, stability metrics, and objective fields.
