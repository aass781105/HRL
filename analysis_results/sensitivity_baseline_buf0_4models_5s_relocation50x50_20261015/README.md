# Baseline sensitivity evaluation

10 methods, seeds [1, 2, 3, 4, 5], 160 arrivals each; 50 simulations. All cases use HRL_MAIN, per-arrival decisions, deterministic upper/lower PPO, referencePPO, evaluation Greedy OP relocation 50/50, and no Gantt output. Training YAMLs keep the legacy swap settings at 0/0 (search disabled). Runs are sequential. 30 cases without any requested/executed Greedy action reuse prior results; their original runtime, logs and search settings are retained. Greedy_Swap_* columns are legacy budget names; Local_Search_Operator identifies relocation.

S=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD. Five OBJ columns cross-score every method. Configured_OBJ is specific to the run's YAML and must not be compared across different weights. Buffer reward mode: zero; zero disables the buffer penalty for every method; production_scaled uses .01 times the production ratio. Buffer penalties are outside OBJ.

HOLD_Count/PPO_Count/Greedy_Count count requested choices. Executed_* counts include the last-event HOLD-to-PPO override. Terminal_Flush_Count records extra residual-buffer cleanup. Stability metrics sum release changes, including terminal cleanup.

summary_statistics.csv has numeric mean and population std; comparison_table.csv formats mean (std). all_step_results.csv contains all STEP records; original per-run logs also retain INIT/FLUSH/END. MK_Before is reconstructed from STEP Time and Raw_Max_Load at CSV precision. ASD is not rescaled. All methods for a seed must have identical environment-file hashes. These are five test instances of one training seed, not repeated independent training.

## Provenance

20 fresh model cases plus 30 prior controls are reported. 8 unnecessarily repeated controls matched the originals on all non-runtime metrics and are archived separately, not double-counted. The redundant control run was stopped; incomplete run folders are excluded. S0/P100 has not been tested and is not substituted by the every-arrival PPO control. Prior controls never invoke Greedy; their original runtime and logs are retained.

## S0/P100 Supplement (2026-10-16)

The omission described above applies to the original 50-case experiment only.
The completed `HLPPO_baseline_S000_P100_bufP.pth` has now been evaluated on the
same Baseline seeds 1-5, with per-arrival decisions and Greedy relocation 50x50.
Its five fresh runs, complete step logs, config/input hashes and summaries are
stored in `../sensitivity_baseline_S000_P100_5s_relocation50x50_20261016/`.
All five runs selected PPO on every arrival; their metrics match the original
cadence-1 control, excluding runtime. These are actual model evaluations, not
substituted control records.

Only `objective_ratio_best_periodic_mean_std.csv` is supplemented with the
S0/P100 HRL row. Its original 14 data rows are preserved. The original raw
50-case CSVs, manifest and other historical summary tables remain unchanged.
The supplement directory retains the pre-edit table and table-update provenance.
