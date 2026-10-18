# HRL_mch2_u300_n15_g1 versus original MCh2

Baseline, urgent, and burst_cluster use the exact original seeds 1-5. Only HRL_mch2_u300_n15_g1 was newly simulated; HRL_mch2 and Slack<0-PPO are reused from mch2_r3_5s_20261002/results. Environment hashes must match.

The new training configuration differs only in gamma (.995 to 1.0); all other hyperparameters retain the original 300-update, 15-environment configuration, and model/output names. Every method is evaluated at each arrival, with referencePPO and Greedy swap 0/0. No Gantt images are generated. This changes one training hyperparameter, with one training seed; it does not establish training-seed robustness.

S = .001*ASD + .1*Flip + 2*MCh. OBJ = .5*MK + .5*TD + S. OBJ_2 and OBJ_3 multiply the entire S term by 2 and 3. Tables show mean (population std); raw ASD is not scaled.

paired_differences.csv uses new minus old; negative KPI deltas are improvements. Positive OBJ_Improvement_Pct is better. Runtime is parallel-test wall time, and cached runtime comes from the earlier run, so it is not an isolated timing benchmark.
