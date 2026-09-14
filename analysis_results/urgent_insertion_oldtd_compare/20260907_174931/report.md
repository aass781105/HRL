# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `6`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[50]`; inserted jobs: `[1, 3, 5]`; k sampling: `urgent Uniform(-1.0, 1.0) and normal Uniform(1.0, 3.0)`.
- Cut rule: `t_cut = Uniform(0.1, 0.8) * initial_makespan`; all new jobs arrive at `t_cut`.
- New-job due date: `due_abs = t_cut + k * total_work`; the lower-level relative due date is `due_abs - t_cut = k * total_work`.
- All methods receive the same old schedule, processing-time matrices, due dates, arrival time, and cut point for each case.
- Insertion methods keep old machine assignments and old relative order. Started old operations are locked; future old operations may be delayed but are not advanced.

## Compared Methods

- `inc_multistart_local` (Optimized multistart + local): Multi-start incremental search followed by restricted local relocation.
- `inc_multistart_oldtd_local` (Multistart old-TD-aware + local): Copy of inc_multistart_local with the time shortlist unioned with the 12 positions having the smallest exact old-job TD increase.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 750.46/337.50 | 1630.67/55.08 | 0.00/0.00 | 17.65/39.46 | 374.94/420.05 | 392.58/405.91 | 137.50/75.45 | 22.33/3.04 |
| full_ppo_stability | 1.000 | 821.64/385.25 | 1637.67/55.25 | 0.00/0.00 | 279.71/188.36 | 346.28/435.27 | 625.99/490.12 | 294.50/168.19 | 9.83/5.24 |
| inc_multistart_local | 1.000 | 889.02/745.42 | 1698.33/59.58 | 0.00/0.00 | 448.85/536.68 | 318.39/361.92 | 767.23/620.28 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_oldtd_local | 1.000 | 1983.57/1660.10 | 1697.17/59.11 | 0.00/0.00 | 443.35/534.46 | 317.72/362.30 | 761.06/617.71 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 2 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 4 | 4 |
| inc_multistart_oldtd_local | 2 | 2 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local | Multistart old-TD-aware + local | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|
| 1 | 238.23 +/- 238.23 | 238.23 +/- 238.23 | 337.57 +/- 255.29 | 318.08 +/- 262.22 |
| 3 | 695.32 +/- 540.04 | 690.82 +/- 535.54 | 595.91 +/- 586.18 | 1020.91 +/- 613.21 |
| 5 | 1368.15 +/- 399.65 | 1354.15 +/- 413.65 | 244.28 +/- 138.40 | 538.97 +/- 132.34 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 3 | 728.22 | 1630.67 | 0.00 | 35.29 | 65.96 | 135.67 | 20.67 |
| normal | Stability PPO | 3 | 823.30 | 1638.67 | 0.00 | 276.73 | 290.06 | 310.67 | 10.00 |
| normal | Optimized multistart + local | 3 | 846.25 | 1688.33 | 0.00 | 335.71 | 374.59 | 0.00 | 0.00 |
| normal | Multistart old-TD-aware + local | 3 | 2007.56 | 1687.00 | 0.00 | 327.71 | 365.26 | 0.00 | 0.00 |
| urgent | Reference PPO | 3 | 772.70 | 1630.67 | 0.00 | 0.00 | 719.21 | 139.33 | 24.00 |
| urgent | Stability PPO | 3 | 819.98 | 1636.67 | 0.00 | 282.69 | 961.91 | 278.33 | 9.67 |
| urgent | Optimized multistart + local | 3 | 931.80 | 1708.33 | 0.00 | 561.99 | 1159.87 | 0.00 | 0.00 |
| urgent | Multistart old-TD-aware + local | 3 | 1959.59 | 1707.33 | 0.00 | 558.99 | 1156.87 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_multistart_local` on `seed01_init50_new1_normal_kp1p4237685005437286` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_normal_kp1p4237685005437286` (`1582.00`).
- Among fixed-Backbone methods, `inc_multistart_oldtd_local` has the lowest mean total TD (`761.06`), while `inc_multistart_oldtd_local` has the lowest mean MK (`1697.17`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `889.02` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `137.50` and old machine changes `22.33`.
- `full_ppo_stability` has mean MK `1637.67`, total TD `625.99`, old flips `294.50`, and old machine changes `9.83`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full post-cut rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_oldtd_compare/20260907_174931`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
