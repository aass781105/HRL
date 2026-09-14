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
- `inc_multistart_beam3_local` (Multistart Beam-3 + local): Copy of inc_multistart_local using construction Beam-3, followed by restricted local relocation.
- `inc_multistart_beam5_local` (Multistart Beam-5 + local): Copy of inc_multistart_local using construction Beam-5, followed by restricted local relocation.
- `full_ppo_reference` (Reference PPO): Reference lower PPO reschedules the post-cut subproblem; it is not fixed-backbone.
- `full_ppo_stability` (Stability PPO): Stability PPO reschedules the post-cut subproblem with stability pair state enabled; it is not fixed-backbone.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_ppo_reference | 1.000 | 835.14/361.08 | 1630.67/55.08 | 0.00/0.00 | 17.65/39.46 | 374.94/420.05 | 392.58/405.91 | 137.50/75.45 | 22.33/3.04 |
| full_ppo_stability | 1.000 | 889.50/383.08 | 1637.67/55.25 | 0.00/0.00 | 279.71/188.36 | 346.28/435.27 | 625.99/490.12 | 294.50/168.19 | 9.83/5.24 |
| inc_multistart_beam3_local | 1.000 | 1984.20/1917.98 | 1689.33/46.89 | 0.00/0.00 | 350.40/371.85 | 336.81/363.42 | 687.22/506.78 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_beam5_local | 1.000 | 3066.31/2964.72 | 1685.33/52.48 | 0.00/0.00 | 346.98/363.18 | 345.51/365.74 | 692.50/508.68 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 941.40/786.67 | 1698.33/59.58 | 0.00/0.00 | 448.85/536.68 | 318.39/361.92 | 767.23/620.28 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 3 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 4 | 3 |
| inc_multistart_beam3_local | 2 | 2 |
| inc_multistart_beam5_local | 0 | 1 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local | Multistart Beam-3 + local | Multistart Beam-5 + local | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|
| 1 | 318.08 +/- 262.22 |
| 3 | 1020.91 +/- 613.21 |
| 5 | 538.97 +/- 132.34 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 3 | 829.84 | 1630.67 | 0.00 | 35.29 | 65.96 | 135.67 | 20.67 |
| normal | Stability PPO | 3 | 907.36 | 1638.67 | 0.00 | 276.73 | 290.06 | 310.67 | 10.00 |
| normal | Multistart Beam-3 + local | 3 | 1924.57 | 1688.33 | 0.00 | 335.71 | 374.59 | 0.00 | 0.00 |
| normal | Multistart Beam-5 + local | 3 | 2956.31 | 1679.67 | 0.00 | 339.70 | 378.59 | 0.00 | 0.00 |
| normal | Optimized multistart + local | 3 | 890.20 | 1688.33 | 0.00 | 335.71 | 374.59 | 0.00 | 0.00 |
| urgent | Reference PPO | 3 | 840.44 | 1630.67 | 0.00 | 0.00 | 719.21 | 139.33 | 24.00 |
| urgent | Stability PPO | 3 | 871.63 | 1636.67 | 0.00 | 282.69 | 961.91 | 278.33 | 9.67 |
| urgent | Multistart Beam-3 + local | 3 | 2043.83 | 1690.33 | 0.00 | 365.10 | 999.84 | 0.00 | 0.00 |
| urgent | Multistart Beam-5 + local | 3 | 3176.32 | 1691.00 | 0.00 | 354.27 | 1006.41 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 3 | 992.61 | 1708.33 | 0.00 | 561.99 | 1159.87 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_multistart_local` on `seed01_init50_new1_normal_kp1p4237685005437286` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_reference` on `seed01_init50_new1_normal_kp1p4237685005437286` (`1582.00`).
- Among fixed-Backbone methods, `inc_multistart_beam3_local` has the lowest mean total TD (`687.22`), while `inc_multistart_beam5_local` has the lowest mean MK (`1685.33`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `941.40` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `137.50` and old machine changes `22.33`.
- `full_ppo_stability` has mean MK `1637.67`, total TD `625.99`, old flips `294.50`, and old machine changes `9.83`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- The four insertion methods search only within the fixed old-schedule backbone; PPO rows are full post-cut rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_beam_compare/20260907_161542`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
