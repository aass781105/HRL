# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `40`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[5, 10, 15, 20]`; due sampling: `alpha Uniform(0.5, 1.0) and K Uniform(7.0, 10.0)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha` and `K`; new-job due dates are `due = t_cut + alpha * (initial_MK - t_cut) + K * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.

## Compared Methods

- `insertion` (Insertion): Official fixed-backbone insertion method: multi-start incremental search followed by restricted local relocation.
- `full_ppo_reference` (Reference PPO): Reference lower PPO fully reschedules the time-zero problem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO fully reschedules the time-zero problem with stability pair state enabled; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 1597.83/189.88 | 1959.33/195.85 | 3396.94/1781.01 | 3480.69/1830.19 | 0.00/0.00 | 3480.69/1830.19 | 290.80/74.92 | 41.73/6.97 |
| full_ppo_stability | 1.000 | 1962.13/223.75 | 1937.72/196.63 | 3396.94/1781.01 | 6370.91/2081.26 | 0.00/0.00 | 6370.91/2081.26 | 704.30/125.85 | 14.15/3.88 |
| insertion | 1.000 | 9000.79/4797.81 | 2058.60/246.42 | 3396.94/1781.01 | 3398.08/1780.93 | 0.00/0.00 | 3398.08/1780.93 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 1 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| insertion | 40 | 40 |

## Total TD by New-Job Count

| New jobs | Insertion | Reference PPO | Stability PPO |
|---:|---:|---:|---:|
| 5 | 3399.64 +/- 1779.39 | 3482.97 +/- 1812.55 | 5563.51 +/- 1877.25 |
| 10 | 3397.46 +/- 1781.26 | 3494.80 +/- 1887.79 | 5939.73 +/- 1903.14 |
| 15 | 3397.54 +/- 1782.37 | 3509.26 +/- 1843.63 | 6828.73 +/- 2086.14 |
| 20 | 3397.68 +/- 1780.70 | 3435.74 +/- 1774.04 | 7151.69 +/- 2042.42 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Reference PPO | 40 | 1597.83 | 1959.33 | 3396.94 | 3480.69 | 3480.69 | 290.80 | 41.73 |
| mk_work | Stability PPO | 40 | 1962.13 | 1937.72 | 3396.94 | 6370.91 | 6370.91 | 704.30 | 14.15 |
| mk_work | Insertion | 40 | 9000.79 | 2058.60 | 3396.94 | 3398.08 | 3398.08 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `full_ppo_reference` on `seed04_init50_new20_mk_work_a0p7848_kp9p8389` (`931.94`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new5_mk_work_a0p8403_kp8p9288` (`1533.00`).
- Among fixed-Backbone methods, `insertion` has the lowest mean total TD (`3398.08`), while `insertion` has the lowest mean MK (`2058.60`).
- `insertion` is the fastest fixed-Backbone method at `9000.79` ms mean. `full_ppo_reference` has mean old flips `290.80` and old machine changes `41.73`.
- `full_ppo_stability` has mean MK `1937.72`, total TD `6370.91`, old flips `704.30`, and old machine changes `14.15`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_mk_work_k7_10_ppo_insertion_v2/20260908_155354`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
