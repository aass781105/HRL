# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `60`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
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
| full_ppo_reference | 1.000 | 804.55/310.84 | 1642.17/84.22 | 256.59/369.23 | 391.12/631.86 | 436.18/617.20 | 827.30/939.35 | 125.08/80.51 | 22.77/9.18 |
| full_ppo_stability | 1.000 | 811.50/325.73 | 1639.22/74.54 | 256.59/369.23 | 737.44/787.13 | 444.42/618.03 | 1181.85/1095.57 | 253.28/173.96 | 11.58/4.77 |
| inc_multistart_beam3_local | 1.000 | 1709.66/1576.65 | 1683.35/93.55 | 256.59/369.23 | 649.94/629.44 | 474.48/641.25 | 1124.42/1092.68 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_beam5_local | 1.000 | 2624.89/2463.30 | 1681.72/94.73 | 256.59/369.23 | 636.46/622.78 | 468.05/621.55 | 1104.51/1072.60 | 0.00/0.00 | 0.00/0.00 |
| inc_multistart_local | 1.000 | 819.70/681.51 | 1684.28/92.51 | 256.59/369.23 | 654.91/650.42 | 470.79/648.15 | 1125.70/1088.44 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 3 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| inc_multistart_local | 39 | 40 |
| inc_multistart_beam3_local | 12 | 13 |
| inc_multistart_beam5_local | 9 | 7 |

## Total TD by New-Job Count

| New jobs | Optimized multistart + local | Multistart Beam-3 + local | Multistart Beam-5 + local | Reference PPO | Stability PPO |
|---:|---:|---:|---:|---:|---:|
| 1 | 431.15 +/- 371.11 | 425.88 +/- 370.76 | 425.88 +/- 370.76 | 410.83 +/- 388.59 | 535.27 +/- 381.81 |
| 3 | 1250.93 +/- 833.49 | 1281.82 +/- 871.92 | 1238.40 +/- 844.65 | 863.74 +/- 797.39 | 1386.46 +/- 826.47 |
| 5 | 1695.02 +/- 1378.20 | 1665.55 +/- 1370.63 | 1649.24 +/- 1351.05 | 1207.34 +/- 1241.40 | 1623.83 +/- 1454.90 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | Reference PPO | 30 | 830.03 | 1641.13 | 256.59 | 339.13 | 371.29 | 122.90 | 22.37 |
| normal | Stability PPO | 30 | 820.39 | 1638.13 | 256.59 | 690.61 | 745.33 | 251.80 | 11.43 |
| normal | Multistart Beam-3 + local | 30 | 1612.37 | 1680.93 | 256.59 | 571.62 | 676.66 | 0.00 | 0.00 |
| normal | Multistart Beam-5 + local | 30 | 2450.00 | 1677.67 | 256.59 | 556.48 | 661.98 | 0.00 | 0.00 |
| normal | Optimized multistart + local | 30 | 778.12 | 1681.80 | 256.59 | 583.63 | 668.88 | 0.00 | 0.00 |
| urgent | Reference PPO | 30 | 779.06 | 1643.20 | 256.59 | 443.11 | 1283.31 | 127.27 | 23.17 |
| urgent | Stability PPO | 30 | 802.61 | 1640.30 | 256.59 | 784.26 | 1618.38 | 254.77 | 11.73 |
| urgent | Multistart Beam-3 + local | 30 | 1806.95 | 1685.77 | 256.59 | 728.27 | 1572.17 | 0.00 | 0.00 |
| urgent | Multistart Beam-5 + local | 30 | 2799.77 | 1685.77 | 256.59 | 716.43 | 1547.04 | 0.00 | 0.00 |
| urgent | Optimized multistart + local | 30 | 861.27 | 1686.77 | 256.59 | 726.20 | 1582.51 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `inc_multistart_local` on `seed01_init50_new1_normal_kp1p4237685005437286` (`0.00`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `full_ppo_stability` on `seed05_init50_new1_urgent_kp0p8730088486172605` (`1450.00`).
- Among fixed-Backbone methods, `inc_multistart_beam5_local` has the lowest mean total TD (`1104.51`), while `inc_multistart_beam5_local` has the lowest mean MK (`1681.72`).
- `inc_multistart_local` is the fastest fixed-Backbone method at `819.70` ms mean. `full_ppo_reference` is not a fixed-Backbone alternative: it has mean old flips `125.08` and old machine changes `22.77`.
- `full_ppo_stability` has mean MK `1639.22`, total TD `1181.85`, old flips `253.28`, and old machine changes `11.58`; compare it with `full_ppo_reference` on the same cases.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full post-cut rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/urgent_insertion_beam_compare/20260907_161706`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: one multi-panel Gantt chart per case.
