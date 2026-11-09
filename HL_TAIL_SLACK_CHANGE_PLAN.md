# HRL Snapshot and Next Tail-Slack Revision

## Status

Commit `8073f7a` records the state33 snapshot below. The agreed state34 revision
has subsequently been implemented in source; its definition and new YAML are
listed below. Existing trained state33 checkpoints are NOT state34 models.
No formal state34 training or performance comparison has been run yet.

## State33 Snapshot: Implemented Before This Revision

- Removed six WIP-tail-slack observation features and two release-cadence
  features: release density and steps since the last release.
- Added four expanding-window arrival-history features: event frequency,
  jobs per arrival, and the mean/population standard deviation of job slack
  frozen at arrival. Initial scheduled jobs and future arrivals are excluded.
- Added a read-only candidate OP1 insertion-slack probe, producing the current
  33-feature observation shared by training and HRL_MAIN. The terminal flag
  is read from its explicit index rather than the final feature.
- Changed Greedy admission to minimum ordinary slack without a sign cutoff.
  The active YAML releases one job per Greedy action. Historical negative-tail
  selection remains available only when explicitly configured.
- Added fixed-case validation that pauses rollout collection and reuses the
  existing worker processes. Training observations, logical-slot progress,
  configuration, and Python/NumPy/Torch RNG states are restored afterward.
- Added per-case/aggregate validation OBJ, SC, and requested action counts.
- Added atomic, plain-state-dict checkpoints for validation-best and last
  weights, with selection metadata. The legacy unsuffixed path remains the
  final model for existing evaluation callers.
- Added paired state32/state33, counterfactual, worker-equivalence, and
  best-versus-last analysis tools and regression coverage. Cached controls
  are reused rather than resimulated.

The current YAML filename retains historical parameter labels; its actual
contents are authoritative:

`yaml_config/HLPPO_mch2_u200_n15_e4_ep5_state33_op1_l1_ent010_005.yml`

| Parameter | Current value |
| --- | --- |
| Updates | 200 |
| Logical environments per update | 30 |
| Maximum parallel workers | 15; two collection waves before one update |
| PPO update epochs | 3 |
| Minibatch size | 1200 |
| Episodes per instance | 20 |
| Gamma / GAE lambda | 1 / 1 |
| Entropy coefficient | 0.01 to 0.0075 |
| Validation | Every 20 updates; three scenarios x seeds 999, 1000, 1001 |
| Greedy training/validation relocation | 0 candidates / 0 passes |
| Established formal-test relocation | 50 candidates / 50 passes |

## Completed Reference Evaluation

The new n30 checkpoint prefix is
`HLPPO_mch2_u200_n30_p15_e3_ep20_mb1200_state33_op1_l1_ent010_0075`.
Validation selected update 180; the last checkpoint is update 200.

Both checkpoints were evaluated on baseline, urgent, and burst_cluster,
each using seeds 1 through 5: 30 new simulations. State32, original mch2,
and Slack-rule controls were reused: 45 cached cases.
Tests use per-arrival decisions, argmax actions, one minimum-ordinary-slack
Greedy job, and relocation 50x50, without plots.

| Method | Baseline OBJ | Urgent OBJ | Burst OBJ | Overall OBJ |
| --- | ---: | ---: | ---: | ---: |
| n30 best validation, update 180 | 2154.21 | 2471.22 | 3917.90 | 2847.78 |
| n30 last, update 200 | 2186.05 | 3183.13 | 4057.29 | 3142.16 |
| Cached state32 | 2205.44 | 2781.27 | 4008.28 | 2998.33 |
| Cached original mch2 | 2039.91 | 2502.20 | 3833.01 | 2791.71 |
| Cached Slack rule | 2146.68 | 2586.45 | 3857.69 | 2863.61 |

Full local results:
`analysis_results/n30_best_last_vs_state32_mch2_3s5_20261021/`.
The baseline objective is
`OBJ = 0.25*(MK + TD) + 0.5*(0.001*ASD + 0.1*Flip + 2*MCh)`.
Historical methods differ in more than one design choice; these are full-method
comparisons, not isolated ablations. Validation uses relocation 0x0 whereas
formal testing uses 50x50. Parallel runtimes are not solver benchmarks.

## Agreed Revision: Implemented in Source

The new configuration is:

`yaml_config/HLPPO_mch2_u200_n30_p15_state34_tailneg_g5_mask.yml`

Its distinct weight prefix is:
`HLPPO_mch2_u200_n30_p15_e3_ep20_mb1200_state34_tailneg_g5_mask_l1_ent010_0075`.
The old YAML, weights, and cached results are preserved. Apart from the selector,
maximum Greedy batch size, and output names, YAML values match the snapshot.
See `HL_STATE_DEFINITION.md` for the current 34-coordinate observation and CSV
schema. Existing OP1 helpers and explicit legacy selectors remain available for
historical analyses, but the new policy paths do not compute OP1 probes.

### Shared Tail-Slack Definition

For the current pre-action buffer, after the current arrival is observed:

```text
T_ref = max(t_now, min(machine_free_time over all machines))
TailSlack(job) = due_date(job) - T_ref - estimated_work(job)
```

Use the current ordinary-slack due-date and workload definitions. Ignore
nonfinite machine tails consistently with the existing selector; if no valid
machine tails exist, use t_now. Clamp past tails to now through T_ref.
Do not substitute average machine tails or a makespan anchor. Historical raw
average-tail diagnostics must not silently become the new policy features.

### Greedy Admission and Action Mask

- Admit only jobs with TailSlack < 0; equality is not eligible.
- Rank eligible jobs by increasing TailSlack, preserving buffer order on ties.
- Select the first min(5, eligible_count) jobs once, before inserting the batch.
  Five is a maximum, not a mandatory batch size and not five candidate trials
  from which only one job is chosen.
- If eligible_count is zero, mask Greedy out before action selection. Do not
  select Greedy and replace it with HOLD, PPO, or another lower method.
- Preserve existing rules for other actions and terminal buffer clearing.
  Forced terminal handling must not bypass Greedy's eligibility/size limits.
- Apply the same eligibility and mask definitions in training, validation,
  HRL_MAIN, and formal tests. Retain collection-time masks for PPO updates;
  apply them consistently to log probabilities, ratios, entropy, sampling,
  and argmax selection.

### Observation Changes

Remove candidate OP1 slack and stop computing that probe for policy
observations. Preserve the existing ordinary-slack, WIP, machine, and cumulative
arrival-history features. Add ONLY these two tail-slack features:

| Feature | Raw calculation | Scope |
| --- | --- | --- |
| Negative tail-slack ratio | count(TailSlack < 0) / buffer_count | All current buffer jobs |
| Negative tail-slack total | sum(max(0, -TailSlack)) | All current buffer jobs |

Both raw features are zero for an empty buffer. The ratio is in [0, 1]; the
total is a nonnegative time quantity and is not capped at five jobs. Preserve
the established state time scaling for the time-valued total and export its
unscaled raw value in diagnostics. Do not add tail minimum, mean, standard
deviation, or Q25. The resulting default manual observation has 34 features:
33 - 1 + 2 = 34. Retrain from scratch; do not pad, warm-start, or silently
adapt an old checkpoint.

### Preserve and Verify

- Keep reward, OBJ, other hyperparameters, action names (HOLD/PPO/Greedy), and
  insertion/relocation mechanics unchanged. APP remains removed.
- Use distinct YAML/model output names to preserve all existing weights and
  historical results. Continue saving both best-validation and last weights.
- Update observation dimensions, terminal-index handling, state/CSV schemas,
  parameter documentation, analysis contracts, and regression tests together.
- Cover empty buffers, zero/positive/negative margins, stable ties, fewer or
  more than five eligible jobs, past/idle machine tails, mask consistency,
  PPO likelihood/entropy, and terminal clearing.
- Treat the admission rule and observation change as one method variant;
  do not attribute any measured improvement solely to one feature or claim
  that this revision is already proven to eliminate training drift.

## Snapshot Scope

This checkpoint commit covers related source, tests, the active YAML, and this
handoff. Generated experiment outputs, binary model artifacts, unrelated CIIE
edits, and pre-existing deletions/moves of old weights or configs are not
included. Existing local artifacts are retained; CSV/plot exclusions continue
to follow the repository's .gitignore.
