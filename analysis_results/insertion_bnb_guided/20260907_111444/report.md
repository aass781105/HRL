# B&B-guided insertion refinement

The original insertion_search_variants.py is unchanged. The experimental copy is insertion_search_variants_bnb_guided.py.

## Target case

| Method | MK | Old TD | New TD | Total TD | Seconds |
|---|---:|---:|---:|---:|---:|
| original | 1803.0 | 1634.39 | 366.81 | 2001.20 | 1.858 |
| full_slots | 1803.0 | 1634.39 | 366.81 | 2001.20 | 2.925 |
| full_slots_suffix_beam3 | 1788.0 | 1530.67 | 264.16 | 1794.83 | 5.628 |
| B&B | 1793.0 | 1624.67 | 335.81 | 1960.47 | 3600.060 |

B&B optimality_proven=0; nodes=59384; candidates=2739426.

The comparison uses objective 0.5 MK + 0.5 TD. Old machines/order are fixed; old operations cannot start earlier than their original start times.

## What changed

- full_slots: evaluate all legal positions during single-operation relocation (the original used a 12-position shortlist).
- full_slots_suffix_beam3: also remove/rebuild the last 2 operations, last 3 operations, or whole new job with beam width 3, then run another relocation pass.
- Every accepted complete solution must improve the objective. The original solution is retained as the fallback.
- Only new operations may move. Final states are checked against the full scheduling evaluator and old-backbone invariants.

## Largest target-case job changes

| Job ID (zero based) | Old job | Original TD | Improved TD | TD reduction |
|---|---:|---:|---:|---:|
| 54 | 0 | 212.55 | 126.55 | 86.00 |
| 52 | 0 | 23.64 | 0.00 | 23.64 |
| 32 | 1 | 151.54 | 129.54 | 22.00 |
| 13 | 1 | 124.41 | 102.41 | 22.00 |
| 29 | 1 | 146.09 | 124.09 | 22.00 |
| 41 | 1 | 290.02 | 275.02 | 15.00 |
| 42 | 1 | 190.61 | 175.61 | 15.00 |
| 17 | 1 | 137.55 | 128.55 | 9.00 |
| 49 | 1 | 145.69 | 152.69 | -7.00 |
| 53 | 0 | 130.62 | 137.62 | -7.00 |
| 14 | 1 | 84.66 | 80.66 | 4.00 |
| 8 | 1 | 123.94 | 120.94 | 3.00 |

## Other seeds

Seeds 1, 2, 4, 5; new jobs 1/3/5; normal and urgent: 24 paired cases. Target seed 3 is excluded.

| Method | Mean MK | Mean TD | Mean seconds | Objective wins / ties / losses |
|---|---:|---:|---:|---:|
| original | 1705.38 | 920.68 | 0.720 | 0 / 24 / 0 |
| full_slots | 1704.58 | 911.28 | 1.391 | 6 / 18 / 0 |
| full_slots_suffix_beam3 | 1697.88 | 889.14 | 2.555 | 13 / 11 / 0 |

## Timing and limits

Refinement has an additional 10-second budget per method; recorded time includes the original incumbent construction once.
These validation runs took place while the long B&B process was active, so wall times can be affected by contention.
This is a quality/runtime tradeoff, not a proven global optimum. The test set is small. Do not infer global superiority from these cases.
The variant does not use B&B operation IDs, placements or seed-specific rules.
