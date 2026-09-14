# Branch-and-Bound Insertion Benchmark

- Case: `seed03_init50_new5_normal_kp2p8545909273354217`
- Initial schedule: `50` jobs; inserted jobs: `5`.
- Objective: `0.5 * MK + 0.5 * total_TD`.
- Old machine assignments and old relative machine order are fixed.
- Every legal machine/queue position is enumerated for the fixed operation order.
- A branch is pruned when its optimistic lower bound is not better than the incumbent.

## Result

- Optimality proven: `False`
- Incumbent from `inc_multistart_local`: `1887.80` ms
- MK: `1793.000000`
- Initial old TD: `182.550256`
- Old TD after insertion: `1624.668748`
- New TD after insertion: `335.805587`
- Total TD after insertion: `1960.474335`
- Objective: `1876.737168`

## Search Statistics

- Nodes: `59384`
- Candidate branches: `2739426`
- Evaluated branches: `2739427`
- Feasible branches: `2051014`
- Pruned by bound: `1989448`
- Rejected cycles: `688413`
- Incumbent updates: `1`
- Timed out: `True`
- Node limit hit: `False`

## Files

- `summary.csv`: result and pruning statistics.
- `schedule_details.csv`: initial and selected operation schedules.
- `gantt/`: initial and Branch-and-Bound comparison chart.
