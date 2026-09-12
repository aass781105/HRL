"""Expanded job-order portfolio copied from the official ``insertion`` method.

The original method is unchanged. This variant keeps the same incremental
search and restricted local relocation, but evaluates a larger set of job
insertion orders before selecting the best complete schedule.
"""

from __future__ import annotations

import random
import sys

from insertion_search_variants import relocate


_main = sys.modules.get("__main__")
if _main is not None and hasattr(_main, "fast_evaluate"):
    o = _main
else:
    import optimize_insertion as o


def _job_stats(initial, jid):
    first = initial.ops[initial.job_sequences[jid][0]]
    work = sum(
        float((op.pt_by_machine[op.pt_by_machine > 0]).mean())
        for key in initial.job_sequences[jid]
        for op in [initial.ops[key]]
    )
    due = float(first.due)
    return due, work, due - work, due / max(work, 1e-9)


def _order_portfolio(initial, seed):
    job_ids = list(initial.new_job_ids)
    stats = {jid: _job_stats(initial, jid) for jid in job_ids}

    orders = [
        tuple(sorted(job_ids, key=lambda jid: o.b._job_priority(initial, jid))),
        tuple(reversed(sorted(job_ids, key=lambda jid: o.b._job_priority(initial, jid)))),
        tuple(sorted(job_ids, key=lambda jid: (stats[jid][0], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (stats[jid][0], stats[jid][1], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (-stats[jid][0], -stats[jid][1], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (-stats[jid][0], stats[jid][1], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (stats[jid][1], stats[jid][0], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (-stats[jid][1], stats[jid][0], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (stats[jid][2], stats[jid][0], int(jid)))),
        tuple(sorted(job_ids, key=lambda jid: (stats[jid][3], stats[jid][0], int(jid)))),
    ]

    rng = random.Random(seed)
    for _ in range(4):
        shuffled = list(job_ids)
        rng.shuffle(shuffled)
        orders.append(tuple(shuffled))
    return list(dict.fromkeys(orders))


def multistart_order_portfolio(initial, seed):
    candidates = [o.search(initial, incremental=True)]
    for order in _order_portfolio(initial, seed):
        candidates.append(
            o.search(
                initial,
                job_order=list(order),
                lookahead=True,
                incremental=True,
            )
        )
    return min(candidates, key=lambda item: item[1].objective)


def solve_variant(initial, method, seed):
    if method != "inc_multistart_order_local":
        raise ValueError(method)
    return relocate(multistart_order_portfolio(initial, seed), seed)
