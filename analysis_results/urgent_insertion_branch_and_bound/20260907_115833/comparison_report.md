# One-hour Branch-and-Bound comparison

Case: seed=3, old jobs=50, new jobs=5, due=normal, k=2.8545909273354217, cut=264.571195.

Objective: 0.5 MK + 0.5 total TD. Old machines, old relative order and original old start-time lower bounds are fixed.

| Method | MK | Old TD | New TD | Total TD | Objective | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| inc_multistart_local | 1803.000 | 1634.394 | 366.806 | 2001.199 | 1902.100 | 1.846 |
| branch_and_bound | 1793.000 | 1624.669 | 335.806 | 1960.474 | 1876.737 | 3601.948 |

Initial old schedule TD: 182.550256; MK: 1564.000.

Objective improvement: 25.362426; total TD improvement: 40.724852.
Optimality proven: False. Search time: 3600.060 seconds.
Nodes: 59384; candidates: 2739426; pruned: 1989448; incumbent updates: 1.

## Interpretation

A better feasible solution was found. Inspect job_comparison.csv and new_operation_comparison.csv to attribute the gain.

## Verification

- Rebuilt the instance and re-ran the unchanged original heuristic.
- Reconstructed the B&B schedule from its exported operation rows.
- Checked complete operation coverage, old machine/order preservation and agreement with the full scheduling evaluator.
- Checked exported operation start/end times and the reported final total TD.
- Original variant file SHA256: 2887f04ea59eaebb963c5d33b8c09e514770ca7722267da2511de9cd40ad1fb2.

Timing is measured wall time; B&B seconds include its initial incumbent construction. The original heuristic timing is a separate rerun.
PPO full rescheduling has a larger feasible search space, so failure to match its TD is not by itself evidence of an insertion bug.
