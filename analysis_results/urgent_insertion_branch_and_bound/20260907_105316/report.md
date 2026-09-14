# Branch-and-Bound Insertion Benchmark

- Case: `seed03_init50_new5_normal_kp2p8545909273354217`
- Initial schedule: `50` jobs; inserted jobs: `5`.
- Objective: `0.5 * MK + 0.5 * total_TD`.
- Old machine assignments and old relative machine order are fixed.
- Every legal machine/queue position is enumerated for the fixed operation order.
- A branch is pruned when its optimistic lower bound is not better than the incumbent.

## Result

- Optimality proven: `False`
- Incumbent from `inc_multistart_local`: `1837.66` ms
- MK: `1803.000000`
- Initial old TD: `182.550256`
- Old TD after insertion: `1634.393600`
- New TD after insertion: `366.805587`
- Total TD after insertion: `2001.199187`
- Objective: `1902.099594`

## Search Statistics

- Nodes: `1155`
- Candidate branches: `49617`
- Evaluated branches: `49617`
- Feasible branches: `31978`
- Pruned by bound: `28702`
- Rejected cycles: `17639`
- Incumbent updates: `0`
- Timed out: `True`
- Node limit hit: `False`

## Files

- `summary.csv`: result and pruning statistics.
- `schedule_details.csv`: initial and selected operation schedules.
- `gantt/`: initial and Branch-and-Bound comparison chart.
