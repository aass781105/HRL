# MCh=2 / MCh=2-R3 comparison

This directory contains validated summaries for `baseline`, `urgent`, and `burst_cluster`. Each scenario has five paired seeds (1-5) and three methods: `HRL_mch2`, `HRL_mch2_r3`, and `Slack<0-PPO`.

## Inputs and outputs

The input files are `results/baseline.csv`, `results/urgent.csv`, and `results/burst_cluster.csv`. `all_seed_results.csv` preserves the full raw detail values and is ordered by scenario, method, then seed. `summary_statistics.csv` reports numeric means and population standard deviations. The files under `tables/` use short metric labels and display each cell as `mean (std)` to two decimal places, including counts. ASD is shown in its raw units with no thousands scaling. `Runtime_s` is elapsed wall time measured while the three scenario processes run in parallel, not isolated solver timing.

`Output_Dir` in the detailed CSV points to each run's output directory; use it to locate and link the corresponding release log (normally the single `*_ppo_release_log.csv` in that directory). `Checkpoint_Path` records the latest checkpoints used on Oct 2, 2026.

## Validation and formulas

The summarizer requires the exact 45 `(scenario, method, seed)` keys, finite nonnegative KPI values, 160 total actions, and identical `Environment_SHA256` values across methods for every scenario/seed pair. The stability term and objectives are checked as follows:

- `S = .001*ASD + .1*Flip + 2*MCh`
- `OBJ_1 = .5*MK + .5*TD + S`
- `OBJ_2 = .5*MK + .5*TD + 2*S`
- `OBJ_3 = .5*MK + .5*TD + 3*S`

All methods evaluate the high-level decision at every arrival. The current Slack<0 rule is `buffer nonempty&&(plain min slack<0 OR any machine no unstarted op)`. The comparison uses swap0/0. This summarizer creates no plots or workbooks. Means and standard deviations are computed over seeds 1-5 using the population standard deviation.
