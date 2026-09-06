# Analysis Documents

## Current Documents

- `lower_ppo_test_runbook.md`: lower-level PPO static and dynamic test procedure.
- `release_strategy_analysis_spec.md`: release-strategy checkpoint fields, CSV schema, and plotting definitions.
- `high_level_insert_action_discussion.md`: current proposal for adding `HOLD`, `INSERT`, and `RESCHEDULE` at the high level.

## Paused or Historical Documents

- `robust_lower_ppo_training_plan.md`: stability PPO design and decisions. Stability PPO is currently paused, but this file is retained as the historical specification for possible future resumption.

## Generated Analysis Reports

- `../analysis_results/dynamic_td_diagnosis_20260824/report.md`
- `../analysis_results/dynamic_td_diagnosis_20260824/overdue_pushback_report.md`

These reports are results from a specific experiment and should not be treated as the current implementation specification.

## Maintenance Rule

New design decisions should be added to the relevant current document. A superseded design should be marked as historical before removal, rather than leaving multiple competing specifications active.
