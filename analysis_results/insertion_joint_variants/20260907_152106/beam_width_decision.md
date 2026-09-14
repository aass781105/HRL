# Beam Width Decision

The same 24 cases were evaluated with the original method, suffix Beam-3,
suffix Beam-5, suffix Beam-7, and Restricted ALNS. The objective is
`0.5 * MK + 0.5 * TD`.

| Method | MK mean | TD mean | Objective mean | Runtime mean | Win/Tie/Loss vs original |
|---|---:|---:|---:|---:|---:|
| Original | 1705.38 | 920.68 | 1313.03 | 0.70 s | - |
| Suffix Beam-3 | 1699.04 | 890.30 | 1294.67 | 2.50 s | 13/11/0 |
| Suffix Beam-5 | 1698.00 | 890.30 | 1294.15 | 2.91 s | 14/10/0 |
| Suffix Beam-7 | 1698.00 | 888.79 | 1293.39 | 3.32 s | 15/9/0 |
| Restricted ALNS | 1696.79 | 888.96 | 1292.87 | 6.59 s | 12/12/0 |

## Decision

`suffix_beam7` is the best next method to investigate. It is only 0.52
Objective worse than Restricted ALNS on average, while taking about half the
time. It also has the most per-case improvements among the suffix variants.

Use `suffix_beam3` when latency is the primary constraint. Use `suffix_beam5`
as the middle setting. Keep Restricted ALNS as an offline quality reference,
not as the default real-time method.

The incumbent fallback prevents these copied variants from returning a result
worse than the original method on the tested cases. This is an empirical
guard, not a proof of global optimality.
