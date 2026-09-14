# Urgent Job Insertion Benchmark Report

## Scope

- Cases: `6`; each case uses one fixed old reference-PPO schedule and one fixed new-job batch.
- Initial jobs: `[40]`; inserted jobs: `[5, 10, 20]`; due sampling: `alpha Uniform(-0.1, 1.5)`.
- No post-schedule cut is applied: the old backbone and all inserted jobs start at time `0`.
- Initial-job due dates use `range3_tight`.
- In `mk_work` mode, each case uses one shared `alpha`; new-job due dates are `due = alpha * initial_MK`.
- All methods receive the same old schedule, processing-time matrices, due dates, and zero arrival time for each case.
- Insertion methods keep old machine assignments and old relative order. Old operations may be delayed by insertion but are not advanced.
- Gantt charts are generated only for seed 1; new-job operations are drawn with black borders.
- Start abs diff sum is computed over old operations as sum(abs(after_start - original_start)); new operations are excluded.

## Compared Methods

- `greedy_insertion_no_relocate` (Greedy insertion without relocate): Analysis-only greedy insertion: the multi-start incremental construction without post-construction relocation.
- `greedy_insertion` (Greedy insertion): Official fixed-backbone greedy insertion method: multi-start incremental search followed by restricted local relocation.
- `greedy_insertion_random_shortlist` (Greedy insertion with random shortlist): Analysis-only greedy insertion: the same construction and relocation order as Greedy insertion, but relocate samples a seeded uniform shortlist of legal positions instead of ranking by finish and delay.

## Aggregate Results

| Method | Feasible | Runtime ms mean/std | MK mean/std | Initial old TD mean/std | Old TD after mean/std | New TD mean/std | Total TD mean/std | Start abs diff sum mean/std | Old flips mean/std | Old MChg mean/std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy_insertion | 1.000 | 6066.55/4056.13 | 1697.17/247.68 | 1819.21/143.61 | 2696.45/1255.32 | 2235.26/2046.47 | 4931.71/3138.04 | 9229.17/10515.51 | 0.00/0.00 | 0.00/0.00 |
| greedy_insertion_no_relocate | 1.000 | 5199.06/3402.78 | 1718.00/267.89 | 1819.21/143.61 | 2769.58/1344.19 | 2444.81/2147.59 | 5214.39/3257.31 | 9576.00/10931.02 | 0.00/0.00 | 0.00/0.00 |
| greedy_insertion_random_shortlist | 1.000 | 5807.57/3932.13 | 1714.33/263.95 | 1819.21/143.61 | 2729.57/1292.61 | 2317.97/2063.04 | 5047.54/3182.69 | 9354.67/10861.74 | 0.00/0.00 | 0.00/0.00 |

## Fixed-Backbone Method Wins

The counts below compare only the 3 fixed-Backbone methods; PPO is excluded because it is allowed to change old machines/order.

| Method | Total TD wins | MK wins |
|---|---:|---:|
| greedy_insertion_no_relocate | 0 | 2 |
| greedy_insertion | 6 | 4 |
| greedy_insertion_random_shortlist | 0 | 0 |

## Total TD by New-Job Count

| New jobs | Greedy insertion without relocate | Greedy insertion | Greedy insertion with random shortlist |
|---:|---:|---:|---:|
| 5 | 1919.13 +/- 229.08 | 1884.38 +/- 208.79 | 1919.13 +/- 229.08 |
| 10 | 9183.73 +/- 813.83 | 8850.74 +/- 959.30 | 9034.56 +/- 887.66 |
| 20 | 4540.30 +/- 2011.61 | 4060.02 +/- 1781.37 | 4188.92 +/- 1768.49 |

## Comparison by New-Job Count

Start abs diff sum is the sum of `abs(after_start - original_start)` over old-job operations. New operations are excluded because they have no original start time.

| New jobs | Method | Cases | Feasible | MK mean/std | TD mean/std | Runtime ms mean/std | Start abs diff sum mean/std | Flip mean/std | Machine change mean/std |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | Greedy insertion without relocate | 2 | 1.000 | 1437.00/87.00 | 1919.13/229.08 | 1782.54/262.12 | 1750.00/603.00 | 0.00/0.00 | 0.00/0.00 |
| 5 | Greedy insertion | 2 | 1.000 | 1429.50/94.50 | 1884.38/208.79 | 1890.26/100.75 | 1672.00/657.00 | 0.00/0.00 | 0.00/0.00 |
| 5 | Greedy insertion with random shortlist | 2 | 1.000 | 1437.00/87.00 | 1919.13/229.08 | 1738.13/58.59 | 1750.00/603.00 | 0.00/0.00 | 0.00/0.00 |
| 10 | Greedy insertion without relocate | 2 | 1.000 | 1658.50/42.50 | 9183.73/813.83 | 3984.70/202.17 | 23619.00/7527.00 | 0.00/0.00 | 0.00/0.00 |
| 10 | Greedy insertion | 2 | 1.000 | 1651.50/41.50 | 8850.74/959.30 | 4757.39/238.50 | 22681.50/7353.50 | 0.00/0.00 | 0.00/0.00 |
| 10 | Greedy insertion with random shortlist | 2 | 1.000 | 1655.50/43.50 | 9034.56/887.66 | 4564.06/165.23 | 23268.00/7609.00 | 0.00/0.00 | 0.00/0.00 |
| 20 | Greedy insertion without relocate | 2 | 1.000 | 2058.50/86.50 | 4540.30/2011.61 | 9829.94/186.32 | 3359.00/2083.00 | 0.00/0.00 | 0.00/0.00 |
| 20 | Greedy insertion | 2 | 1.000 | 2010.50/38.50 | 4060.02/1781.37 | 11551.99/210.45 | 3334.00/2096.00 | 0.00/0.00 | 0.00/0.00 |
| 20 | Greedy insertion with random shortlist | 2 | 1.000 | 2050.50/78.50 | 4188.92/1768.49 | 11120.54/141.18 | 3046.00/2112.00 | 0.00/0.00 | 0.00/0.00 |

## Results by Due Group

Urgent and normal cases are summarized separately; values are means across seeds and new-job counts.

| Due group | Method | Cases | Runtime ms | MK | Initial old TD | Old TD after | Total TD | Old flips | Old MChg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mk_work | Greedy insertion | 6 | 6066.55 | 1697.17 | 1819.21 | 2696.45 | 4931.71 | 0.00 | 0.00 |
| mk_work | Greedy insertion without relocate | 6 | 5199.06 | 1718.00 | 1819.21 | 2769.58 | 5214.39 | 0.00 | 0.00 |
| mk_work | Greedy insertion with random shortlist | 6 | 5807.57 | 1714.33 | 1819.21 | 2729.57 | 5047.54 | 0.00 | 0.00 |

## Interpretation

- Best single feasible case by total TD: `greedy_insertion` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1675.59`). This is not an aggregate winner; use `method_summary.csv` for means/std.
- Best single feasible case by makespan: `greedy_insertion` on `seed01_init40_new5_mk_work_a1p0475_kp0` (`1335.00`).
- Among fixed-Backbone methods, `greedy_insertion` has the lowest mean total TD (`4931.71`), while `greedy_insertion` has the lowest mean MK (`1697.17`).
- `greedy_insertion_no_relocate` is the fastest fixed-Backbone method at `5199.06` ms mean. Reference PPO was not included in this run.
- For fixed-backbone methods, non-zero old flip or machine-change counts indicate an implementation error and should be investigated. The CSV makes these constraints auditable per case.
- A lower total TD for an insertion method can still come with a higher new-job TD tradeoff; inspect `td_old_after`, `td_new_after`, and `delta_td_old` separately.

## Reproducibility

- Reference model: `trained_weights/lower_level/referencePPO.pth`; stability model: `trained_weights/lower_level/stabilityPPO.pth`.
- Selected insertion methods search only within the fixed old-schedule backbone; PPO rows are full time-zero rescheduling references.
- Output directory: `C:/Users/123/Desktop/李信翰/碩一/PPO_FJSP/FJSP-DRL-main_NO_GNN/analysis_results/relocate_shortlist_smoke/20260912_160550`.
- Failed rows: `0`; failures are retained instead of silently falling back to another method.

## Files

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases for each method.
- `due_method_summary.csv`: method means separated into urgent and normal due groups.
- `group_summary.csv`: grouped means by new-job count, k value, and method.
- `new_job_summary.csv`: long-form means/std by new-job count for MK, TD, runtime, start-time shift, PPO flips, and machine changes.
- `new_job_comparison.csv`: one wide comparison row for each new-job count.
- `schedule_details.csv`: operation-level before/after schedule details.
- `case_metadata.csv`: fixed case generation metadata.
- `gantt/`: seed 1 only, one multi-panel Gantt chart per new-job count; new-job operations have black borders.
