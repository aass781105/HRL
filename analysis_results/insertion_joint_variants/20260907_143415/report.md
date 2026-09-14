# Joint Insertion Variants Benchmark

Input: `analysis_results\insertion_joint_variants\20260907_143415\comparison.csv`

## Overall

| Method | MK mean | TD mean | Objective mean | Runtime ms | Win/Tie/Loss vs original |
|---|---:|---:|---:|---:|---:|
| original | 1803.00 | 2001.20 | 1902.10 | 1865.4 | 0/0/0 |
| suffix_beam5 | 1788.00 | 1794.83 | 1791.42 | 6520.5 | 1/0/0 |
| whole_job_beam5 | 1803.00 | 2001.20 | 1902.10 | 5416.8 | 0/1/0 |
| two_job_beam3 | 1798.00 | 1832.81 | 1815.41 | 7921.6 | 1/0/0 |
| regret2 | 1803.00 | 2001.20 | 1902.10 | 4825.6 | 0/1/0 |
| restricted_alns | 1798.00 | 1903.36 | 1850.68 | 10003.9 | 1/0/0 |

The win/tie/loss columns compare per-case objective against the original method. The original row is reported as 0/0/0.

## By Insert Count and Due Class

| New jobs | Due | Method | MK mean | TD mean | Objective mean | Runtime ms |
|---:|---|---|---:|---:|---:|---:|
| 5 | normal | original | 1803.00 | 2001.20 | 1902.10 | 1865.4 |
| 5 | normal | suffix_beam5 | 1788.00 | 1794.83 | 1791.42 | 6520.5 |
| 5 | normal | whole_job_beam5 | 1803.00 | 2001.20 | 1902.10 | 5416.8 |
| 5 | normal | two_job_beam3 | 1798.00 | 1832.81 | 1815.41 | 7921.6 |
| 5 | normal | regret2 | 1803.00 | 2001.20 | 1902.10 | 4825.6 |
| 5 | normal | restricted_alns | 1798.00 | 1903.36 | 1850.68 | 10003.9 |

## Interpretation

- `suffix_beam5` searches all legal insertion slots while jointly rebuilding a bounded suffix of new jobs.
- `whole_job_beam5` jointly rebuilds all new jobs but does not necessarily improve the incumbent when the search horizon is limited.
- `two_job_beam3` is a cheaper local coordination variant.
- `regret2` prioritizes the job with the largest gap between its best and second-best insertion options; it falls back to the original solution if its partial construction cannot improve it.
- `restricted_alns` performs bounded destroy/repair on new jobs and is capped by the configured extra search time.

The runtime values include the complete method call for each case, so they are wall-clock comparisons rather than only scoring costs.
