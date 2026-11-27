"""Validate an absolute-time schedule before committing a dynamic release."""
import math


def validate_schedule(rows, jobs, n_machines, before=(), t_now=0.0,
                      method="ppo_reschedule", tolerance=1e-5,
                      fixed_before=None, greedy_repaired_job_ids=()):
    by_key, by_job = {}, {}
    machines = [[] for _ in range(n_machines)]
    for row in rows:
        key = int(row["job"]), int(row["op"])
        m = int(row["machine"])
        start, end = float(row["start"]), float(row["end"])
        if key in by_key:
            raise ValueError(f"Duplicate scheduled operation: {key}")
        if not 0 <= m < n_machines or not all(map(math.isfinite, (start, end))) or end <= start:
            raise ValueError(f"Invalid scheduled operation: {key}")
        if "duration" in row and abs(float(row["duration"]) - (end - start)) > tolerance:
            raise ValueError(f"Duration mismatch: {key}")
        by_key[key] = row
        by_job.setdefault(key[0], []).append(row)
        machines[m].append(row)
    for machine in machines:
        ordered = sorted(machine, key=lambda r: (float(r["start"]), float(r["end"])))
        for first, second in zip(ordered, ordered[1:]):
            if float(first["end"]) > float(second["start"]) + tolerance:
                raise ValueError("Machine overlap in returned schedule")
    for job_rows in by_job.values():
        ordered = sorted(job_rows, key=lambda r: int(r["op"]))
        for first, second in zip(ordered, ordered[1:]):
            if float(first["end"]) > float(second["start"]) + tolerance:
                raise ValueError("Job precedence violation in returned schedule")
    previous = {(int(r["job"]), int(r["op"])): r for r in before}
    repaired = set(greedy_repaired_job_ids)
    backbone = {
        key for key, row in previous.items()
        if key[0] not in repaired or float(row["start"]) < t_now
    }
    expected = set(previous)
    for job in jobs:
        offset = int(job.meta.get("op_offset", 0))
        for index, op in enumerate(job.operations, offset):
            key = int(job.job_id), index
            expected.add(key)
            if key not in by_key:
                raise ValueError(f"Missing operation: {key}")
            row = by_key[key]
            pt = op.proc_time_on(int(row["machine"]))
            if pt <= 0 or abs(float(row["end"]) - float(row["start"]) - pt) > tolerance:
                raise ValueError(f"Ineligible machine or incorrect processing time: {key}")
            if float(row["start"]) < float(job.meta.get("t_arrive", 0.0)) - tolerance:
                raise ValueError(f"Operation scheduled before arrival: {key}")
    if set(by_key) != expected:
        raise ValueError("Returned operation set differs from input job set")
    for key, row in by_key.items():
        old = previous.get(key)
        if old is None:
            fixed = False
        elif fixed_before is not None:
            fixed = float(old["start"]) < float(fixed_before)
        else:
            fixed = float(old["start"]) < t_now
        if fixed:
            if any(abs(float(row[k]) - float(old[k])) > tolerance for k in ("machine", "start", "end")):
                raise ValueError(f"Fixed operation changed: {key}")
        elif float(row["start"]) < t_now - tolerance:
            raise ValueError(f"New plan starts before release time: {key}")
        if key in backbone and method == "greedy_insertion":
            if int(row["machine"]) != int(old["machine"]):
                raise ValueError(f"Greedy changed the old backbone: {key}")
    if method == "greedy_insertion":
        for m in range(n_machines):
            old_order = [(int(r["job"]), int(r["op"])) for r in sorted(
                (r for r in before if int(r["machine"]) == m
                 and (int(r["job"]), int(r["op"])) in backbone), key=lambda r: float(r["start"]))]
            new_order = [(int(r["job"]), int(r["op"])) for r in sorted(
                (r for r in rows if int(r["machine"]) == m and (int(r["job"]), int(r["op"])) in backbone),
                key=lambda r: float(r["start"]))]
            if old_order != new_order:
                raise ValueError("Greedy changed old machine order")
