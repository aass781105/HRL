"""External due-date events: fixed event times, online job selection."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from model.hl_gate_state import compute_buffer_tail_slack_stats


@dataclass(frozen=True)
class DueDateChangeSettings:
    count: int
    advances: int
    delays: int
    fractions: tuple

    @classmethod
    def from_config(cls, config):
        counts = tuple(getattr(config, f"hl_due_date_{key}_count", 0)
                       for key in ("change", "advance", "delay"))
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in counts):
            raise ValueError("Due-date event counts must be nonnegative integers")
        count, advances, delays = counts
        if advances + delays != count:
            raise ValueError("Due-date advance count plus delay count must equal change count")
        percentages = getattr(config, "hl_due_date_change_percentages", (30, 50, 70))
        if not isinstance(percentages, (list, tuple)) or not percentages or any(
            isinstance(p, bool) or not isinstance(p, Real) or not 0 < p < 100 for p in percentages
        ) or len(set(percentages)) != len(percentages):
            raise ValueError("Due-date percentages must be a nonempty list of distinct values between 0 and 100")
        return cls(int(count), int(advances), int(delays), tuple(float(p) / 100 for p in percentages))

    def draw_plan(self, seed, first, last):
        if self.count == 0:
            return deque()
        low, high = np.nextafter(first, last), np.nextafter(last, first)
        if not low < high:
            raise ValueError("Due-date events require a nonempty interval between first and last arrival")
        rng = np.random.default_rng([int(seed), 7139])
        times = np.sort(rng.uniform(low, high, size=self.count))
        signs = rng.permutation(([-1] * self.advances) + ([1] * self.delays))
        fractions = rng.choice(self.fractions, size=self.count)
        return deque(DueDateEvent(i, float(t), int(s), float(p))
                     for i, (t, s, p) in enumerate(zip(times, signs, fractions), 1))


@dataclass(frozen=True)
class DueDateEvent:
    event_id: int
    time: float
    sign: int
    fraction: float


def apply_due_date_event(event, orch, due_dates, changed_jobs, rng):
    """Update one currently eligible job and return a reproducible audit record."""
    finishes = {}
    for row in orch._last_full_rows:
        jid = int(row["job"])
        finishes[jid] = max(finishes.get(jid, float("-inf")), float(row["end"]))
    buffer_ids = {int(job.job_id) for job in orch.buffer}
    jobs = {int(job.job_id): job for job in (*orch._last_jobs_snapshot, *orch.buffer)}
    candidates = [
        jid for jid in sorted(jobs)
        if jid not in changed_jobs and due_dates[jid] > event.time
        and (jid in buffer_ids or finishes.get(jid, float("-inf")) > event.time)
    ]
    record = dict(
        event_id=event.event_id, time=event.time,
        direction="advance" if event.sign < 0 else "delay", fraction=event.fraction,
        candidate_count=len(candidates), applied=bool(candidates),
        job_id=None, job_status="no_candidate", old_due=None, new_due=None,
        td_change=0.0, action="not_decided", released_jobs=0, pure_reschedule=False,
        repaired_job_ids=[],
    )
    if not candidates:
        return record
    jid = int(rng.choice(candidates))
    old_due = float(due_dates[jid])
    new_due = old_due + event.sign * event.fraction * (old_due - event.time)
    due_dates[jid] = new_due
    jobs[jid].meta["due_date"] = new_due
    changed_jobs.add(jid)
    in_buffer = jid in buffer_ids
    finish = finishes.get(jid)
    record.update(
        job_id=jid, job_status="buffer" if in_buffer else "scheduled_unfinished",
        old_due=old_due, new_due=new_due,
        td_change=0.0 if in_buffer else max(0.0, finish - new_due) - max(0.0, finish - old_due),
    )
    return record


class DueDateStateMemory:
    """Track pending due changes without changing dates or TD accounting."""

    def __init__(self):
        self._pending = {}
        self._latest = None

    def record_change(self, record):
        if record["applied"]:
            jid = record["job_id"]
            self._pending[jid] = (
                max(0.0, record["td_change"]), record["new_due"] - record["old_due"],
            )
            self._latest = jid

    def _forget(self, job_ids):
        for jid in job_ids:
            self._pending.pop(jid, None)
            if self._latest == jid:
                self._latest = None

    def pending_job_ids(self):
        """Return all tagged jobs, newest first, independently of the latest-state slot."""
        return tuple(reversed(self._pending))

    def forget_completed(self, orch, time):
        if not self._pending:
            return
        finishes = {}
        for row in orch._last_full_rows:
            jid = int(row["job"])
            if jid in self._pending:
                finishes[jid] = max(finishes.get(jid, float("-inf")), float(row["end"]))
        self._forget(jid for jid, end in finishes.items() if end <= time)

    def on_dispatch(self, method, result):
        if method == "greedy_insertion":
            self._forget(result.get("attempted_repair_job_ids", ()))
        if result.get("operations_count", 0) <= 0:
            return
        if method == "ppo_reschedule":
            self._pending.clear()
            self._latest = None
        elif method == "greedy_insertion":
            self._forget(result.get("released_job_ids", ()))
            self._forget(result.get("repaired_job_ids", ()))

    def features(self, orch, time):
        """Return raw TD, location, slack, op count, work and signed due shift."""
        movable = set()
        if self._pending:
            movable.update(job.job_id for job in orch.buffer if job.job_id in self._pending)
            movable.update(
                int(row["job"]) for row in orch._last_full_rows
                if int(row["job"]) in self._pending and float(row["start"]) >= time
            )
        accumulated = sum(td for jid, (td, _) in self._pending.items() if jid in movable)
        latest = self._latest
        if latest is None:
            return accumulated, 0, 0.0, 0, 0.0, 0.0
        due_shift = self._pending[latest][1]
        for job in orch.buffer:
            if job.job_id == latest:
                stats = compute_buffer_tail_slack_stats([job], orch.machine_free_time, time)
                return accumulated, 1, stats["avg_slack"], len(job.operations), stats["total_work"], due_shift
        job = next((job for job in orch._last_jobs_snapshot if job.job_id == latest), None)
        rows = [row for row in orch._last_full_rows if int(row["job"]) == latest]
        if job is None or not rows:
            return accumulated, 0, 0.0, 0, 0.0, 0.0
        slack = float(job.meta["due_date"]) - max(float(row["end"]) for row in rows)
        offset = int(job.meta.get("op_offset", 0))
        # The full PPO scheduler freezes starts strictly before the decision time.
        future = {int(row["op"]) for row in rows if float(row["start"]) >= time}
        remaining = [op for i, op in enumerate(job.operations, offset) if i in future]
        work = sum(float(op.avg_proc_time) for op in remaining)
        return accumulated, -1, slack, len(remaining), work, due_shift
