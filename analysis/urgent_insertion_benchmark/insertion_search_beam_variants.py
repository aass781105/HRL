"""Beam-width variants copied from the official ``insertion`` method.

The original method remains in ``insertion_search_variants.py``.  These
variants keep its multi-start order generation and restricted local
relocation, and only widen the construction search with a bounded beam.
"""

from __future__ import annotations

import random
import sys

from insertion_search_variants import relocate


# Reuse the benchmark runner's module when this file is imported by the
# runner.  The fallback keeps the module usable from the optimization tools.
_main = sys.modules.get("__main__")
if _main is not None and hasattr(_main, "fast_evaluate"):
    o = _main
else:
    import optimize_insertion as o


def _multistart_orders(initial, seed):
    default = sorted(initial.new_job_ids, key=lambda j: o.b._job_priority(initial, j))
    shuffled = list(default)
    random.Random(seed).shuffle(shuffled)
    return dict.fromkeys(
        [
            tuple(default),
            tuple(reversed(default)),
            tuple(shuffled),
        ]
    )


def _beam_multistart(initial, seed, width):
    """Run the original multistart construction with a bounded beam."""
    candidates = [o.search(initial, incremental=True)]
    for order in _multistart_orders(initial, seed):
        candidates.append(
            o.search(
                initial,
                width=width,
                job_order=list(order),
                lookahead=True,
                incremental=True,
            )
        )
    return min(candidates, key=lambda item: item[1].objective)


def solve_variant(initial, method, seed):
    """Solve one copied multistart Beam variant."""
    if method == "inc_multistart_beam3_local":
        candidate = _beam_multistart(initial, seed, width=3)
    elif method == "inc_multistart_beam5_local":
        candidate = _beam_multistart(initial, seed, width=5)
    else:
        raise ValueError(method)
    return relocate(candidate, seed)
