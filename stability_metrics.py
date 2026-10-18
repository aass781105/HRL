"""Release-level schedule stability metrics shared by training and validation."""

import itertools
import math
from typing import Dict, Iterable, List, Mapping, Union


ABS_START_TIME_DEVIATION_WEIGHT = 0.001
PAIR_FLIP_WEIGHT = 0.1
MACHINE_CHANGE_WEIGHT = 2.0


def get_objective_component_weights(config):
    """Return MK/TD/ASD/Flip/MCh weights without normalizing raw costs."""
    stability = float(getattr(config, "hl_obj_stability_coef", 1.0))
    performance = float(getattr(config, "hl_obj_performance_coef", 1.0))
    if not all(math.isfinite(value) and value >= 0.0 for value in (stability, performance)):
        raise ValueError("Objective coefficients must be finite and nonnegative")
    if stability + performance <= 0.0:
        raise ValueError("At least one objective coefficient must be positive")
    return (
        0.5 * performance,
        0.5 * performance,
        ABS_START_TIME_DEVIATION_WEIGHT * stability,
        PAIR_FLIP_WEIGHT * stability,
        MACHINE_CHANGE_WEIGHT * stability,
    )


def _stability_op_key(row: Mapping[str, object]):
    return int(row["job"]), int(row["op"])


def _future_schedule_rows(
    rows: Iterable[Mapping[str, object]],
    sim_time: float,
) -> List[dict]:
    return [
        dict(row)
        for row in rows
        if float(row["start"]) > float(sim_time)
    ]


def _schedule_sequence_by_machine(
    rows: Iterable[Mapping[str, object]],
) -> Dict[int, List[tuple]]:
    grouped: Dict[int, List[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["machine"]), []).append(dict(row))
    return {
        machine: [
            _stability_op_key(row)
            for row in sorted(
                machine_rows,
                key=lambda item: (
                    float(item["start"]),
                    float(item["end"]),
                    int(item["job"]),
                    int(item["op"]),
                ),
            )
        ]
        for machine, machine_rows in grouped.items()
    }


def compute_dynamic_stability_counts(
    before_rows: Iterable[Mapping[str, object]],
    after_rows: Iterable[Mapping[str, object]],
    sim_time: float,
) -> Dict[str, Union[int, float]]:
    """Compute stability costs caused by one release.

    Only old operations present before and after the release, with starts after
    ``sim_time`` in both plans, are compared. Machine changes count directly;
    same-machine order reversals count as pair flips. Start-time deviation is
    measured for every common old operation, including machine changes.
    """
    before = _future_schedule_rows(before_rows, sim_time)
    after = _future_schedule_rows(after_rows, sim_time)
    before_map = {_stability_op_key(row): row for row in before}
    after_map = {_stability_op_key(row): row for row in after}
    common_keys = set(before_map) & set(after_map)

    abs_start_time_deviation = sum(
        abs(float(after_map[key]["start"]) - float(before_map[key]["start"]))
        for key in common_keys
    )
    common_operation_count = len(common_keys)
    machine_change_count = sum(
        int(after_map[key]["machine"]) != int(before_map[key]["machine"])
        for key in common_keys
    )

    before_sequences = _schedule_sequence_by_machine(before)
    after_sequences = _schedule_sequence_by_machine(after)
    pair_flip_count = 0
    for machine in sorted(set(before_sequences) | set(after_sequences)):
        before_sequence = before_sequences.get(machine, [])
        after_position = {
            key: index
            for index, key in enumerate(after_sequences.get(machine, []))
        }
        comparable = [
            key
            for key in before_sequence
            if key in common_keys
            and int(after_map[key]["machine"]) == machine
            and key in after_position
        ]
        before_position = {
            key: index for index, key in enumerate(before_sequence)
        }
        for first, second in itertools.combinations(comparable, 2):
            before_delta = before_position[first] - before_position[second]
            after_delta = after_position[first] - after_position[second]
            if before_delta * after_delta < 0:
                pair_flip_count += 1

    return {
        "pair_flip_count": int(pair_flip_count),
        "machine_change_count": int(machine_change_count),
        "common_operation_count": int(common_operation_count),
        "abs_start_time_deviation": float(abs_start_time_deviation),
        "abs_start_time_deviation_mean": float(
            abs_start_time_deviation / common_operation_count
            if common_operation_count
            else 0.0
        ),
    }


def compute_release_stability_cost(metrics: Mapping[str, object]) -> float:
    """Return the raw weighted stability cost caused by one release."""
    return float(
        ABS_START_TIME_DEVIATION_WEIGHT
        * float(metrics.get("abs_start_time_deviation", 0.0))
        + PAIR_FLIP_WEIGHT * float(metrics.get("pair_flip_count", 0.0))
        + MACHINE_CHANGE_WEIGHT
        * float(metrics.get("machine_change_count", 0.0))
    )
