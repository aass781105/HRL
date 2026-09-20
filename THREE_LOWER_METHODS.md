# Unified Four-Action Upper Mode

The project uses one high-level action space combining HOLD with the three
lower scheduling methods. `hl_action_mode=lower_methods` is the only supported
mode.

## Activation

Use the provided YAML configuration:

```text
python train_hl_ppo_gate.py --config yaml_config/train_hl_lower_methods_example.yml
```

The fixed action mapping is:

| Action | Method | Meaning |
| ---: | --- | --- |
| 0 | `HOLD` | Keep the current buffer and schedule unchanged |
| 1 | `ppo_reschedule` | Reschedule the released batch with PPO |
| 2 | `greedy_insertion` | Insert the released batch with greedy insertion |
| 3 | `ppo_append` | Schedule only buffered jobs with PPO append semantics |

HOLD is allowed on non-terminal arrivals. On the terminal event, choosing
HOLD is converted to action `1` (`ppo_reschedule`) so no buffered jobs remain
unprocessed. Choosing any of the three scheduling actions at the terminal
event keeps that selected method.

`hl_gate_decision_interval` must be a positive integer, and `scheduler_type`
must be exactly `PPO`. When the interval is greater than `1`, intermediate
arrival events are executed as automatic `HOLD` actions. The upper policy
therefore uses four logits and both PPO lower methods reuse the existing frozen
lower PPO checkpoint.

## Dynamic-To-Static Contract

The initial schedule uses the existing lower PPO. At release time `t_e`, the
three scheduling methods have different scopes:

- `ppo_reschedule`: freeze operations with `start < t_e`; slice each old job
  to its unstarted suffix and combine those suffixes with the buffer. PPO can
  change machine assignment and order of all unstarted operations.
- `greedy_insertion`: retain old machine assignments, relative machine order,
  and old start-time lower bounds. Insert new jobs sequentially in due-date
  order, using suffix lookahead and `0.5 * makespan + 0.5 * total_tardiness`.
  Future old operations can be delayed but cannot be advanced. Started
  operations remain fixed. The implementation is standalone
  `greedy_insertion.py`.
- `ppo_append`: submit only buffered new jobs to PPO. Every old operation keeps
  its exact machine, start, and end. Each machine starts available at the later
  of `t_e` and its old schedule tail. Gap insertion is disabled for this solve,
  even when globally enabled.

For full rescheduling, machine availability includes the end of any running
operation; job readiness includes the end of its running predecessor. An
operation starting exactly at `t_e` is unstarted, not locked. Original job IDs
and global operation indices are retained through suffix `op_offset` values.
Completely finished jobs remain in schedule history, not in the PPO batch.

PPO observations use due dates relative to `t_e`, while true due dates,
readiness times, returned rows, and KPI accounting remain absolute. The PPO
environment's `time_origin` is `t_e`, including append mode; it is not the
largest machine tail.

Before committing, a shared validator checks operation coverage, processing
times, eligibility, machine conflicts, job precedence, and method-specific
fixed-operation constraints. A failed solve restores the buffer and schedule
state rather than consuming the arriving jobs.

## Validation Stability Metrics

The validation `*_ppo_release_log.csv` records the following metrics for each
release event:

- `Common_Old_Operation_Count`: old operations present before and after the
  release, with `start > t_e` in both schedules.
- `Abs_Start_Time_Deviation`: the sum of
  `abs(after_start - before_start)` over those common old operations.
- `Abs_Start_Time_Deviation_Mean`: the sum above divided by
  `Common_Old_Operation_Count`.
- `Pair_Flip_Count`: same-machine old-operation order reversals.
- `Machine_Change_Count`: old operations assigned to a different machine.

New operations, missing operations, and operations already started at the
release time are excluded from all of these comparisons. HOLD does not create
a release comparison row. The `sample_runs_summary.csv` contains the same
metrics aggregated per run, including mean, standard deviation, and total.

The composite validation objective uses the raw cumulative metrics:

```text
Obj = 0.5 * Makespan
    + 0.5 * Total_Tardiness
    + 0.0005 * Abs_Start_Time_Deviation
    + 0.1 * Pair_Flip_Count
    + 1.0 * Machine_Change_Count
```

The `obj` column in `sample_runs_summary.csv` uses this composite objective.
The original `0.5 * Makespan + 0.5 * Total_Tardiness` value is retained as
`performance_obj`. Release logs expose the corresponding `Objective` and
`Global_Objective` columns.

## Checkpoints

The four-action upper policy requires a new checkpoint. Existing two-action
gate checkpoints are incompatible and are rejected rather than loaded
silently. The example uses `hl_ppo_name=hl_lower_methods_4action` so training
does not overwrite older weights.
