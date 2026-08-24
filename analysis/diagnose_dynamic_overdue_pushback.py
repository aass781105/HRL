"""Check whether already-overdue active jobs are pushed later at reschedules."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


CASES = {
    "mk3_burst_seed2": Path(
        "plots/global/20260824_212734_diagnostic_mk3_burst_seed2_seed002"
    ),
    "mk5_burst_seed2": Path(
        "plots/global/20260824_213642_diagnostic_mk5_burst_seed2_seed002"
    ),
    "mk5_urgent_seed2": Path(
        "plots/global/20260824_214605_diagnostic_mk5_urgent_seed2_seed002"
    ),
}
OUTPUT = Path("analysis_results/dynamic_td_diagnosis_20260824")


def detail_number(path: Path) -> int:
    match = re.search(r"details_r(\d+)_", path.name)
    return int(match.group(1)) if match else -1


def job_table(path: Path, sim_time: float) -> pd.DataFrame:
    rows = pd.read_csv(path)
    numeric = ["job", "op", "start", "end", "duration", "arrive_time", "due_date", "is_urgent", "due_date_k"]
    for column in numeric:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["job"] = rows["job"].astype(int)
    grouped = rows.groupby("job", sort=True)
    jobs = grouped.agg(
        finish=("end", "max"),
        due=("due_date", "first"),
        arrive=("arrive_time", "first"),
        urgent=("is_urgent", "max"),
        due_k=("due_date_k", "first"),
    ).reset_index().set_index("job")
    future_ops = grouped["end"].apply(
        lambda values: int((values > sim_time + 1e-8).sum())
    )
    jobs["future_ops"] = jobs.index.map(future_ops).fillna(0).astype(int)
    return jobs


def analyze_case(name: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    log_path = sorted(root.glob("*_release_log.csv"))[0]
    log = pd.read_csv(log_path)
    event_num = pd.to_numeric(log["Event_ID"], errors="coerce")
    log = log.loc[event_num.notna()].copy().reset_index(drop=True)
    log["Event_ID"] = event_num.loc[event_num.notna()].astype(int).to_numpy()
    details = sorted(root.glob("details_*.csv"), key=detail_number)
    if len(details) != len(log):
        raise RuntimeError(f"{name}: detail/log count mismatch")

    event_rows = []
    job_rows = []
    previous = None
    for detail_path, (_, release) in zip(details, log.iterrows()):
        event_id = int(release["Event_ID"])
        sim_time = float(release["Release_Time"])
        current = job_table(detail_path, sim_time)
        current["current_overdue"] = (
            (current["future_ops"] > 0) & (current["due"] < sim_time - 1e-8)
        )
        current["td"] = (current["finish"] - current["due"]).clip(lower=0.0)
        current["finish_shift"] = np.nan
        current["td_shift"] = np.nan
        current["pushed_later"] = False

        if previous is not None:
            common = current.index.intersection(previous.index)
            current.loc[common, "finish_shift"] = (
                current.loc[common, "finish"] - previous.loc[common, "finish"]
            )
            previous_td = (previous.loc[common, "finish"] - previous.loc[common, "due"]).clip(lower=0.0)
            current.loc[common, "td_shift"] = current.loc[common, "td"] - previous_td
            current.loc[common, "pushed_later"] = current.loc[common, "finish_shift"] > 1e-8

        overdue = current[current["current_overdue"]].copy()
        pushed = overdue[overdue["pushed_later"]].copy()
        pushed_td_increase = pushed["td_shift"].clip(lower=0.0).sum()
        event_rows.append(
            {
                "case": name,
                "event_id": event_id,
                "sim_time": sim_time,
                "active_overdue_jobs": int(len(overdue)),
                "active_overdue_td": float(overdue["td"].sum()),
                "active_overdue_urgent_jobs": int((overdue["urgent"] > 0.5).sum()),
                "active_overdue_urgent_td": float(overdue.loc[overdue["urgent"] > 0.5, "td"].sum()),
                "overdue_pushed_later_jobs": int(len(pushed)),
                "overdue_pushed_later_td_increase": float(pushed_td_increase),
                "max_overdue_finish_shift": float(pushed["finish_shift"].max()) if not pushed.empty else 0.0,
            }
        )
        for job, row in pushed.iterrows():
            job_rows.append(
                {
                    "case": name,
                    "event_id": event_id,
                    "sim_time": sim_time,
                    "job": int(job),
                    "urgent": int(row["urgent"] > 0.5),
                    "due_k": float(row["due_k"]),
                    "due": float(row["due"]),
                    "finish_before": float(row["finish"] - row["finish_shift"]),
                    "finish_after": float(row["finish"]),
                    "finish_shift": float(row["finish_shift"]),
                    "td_after": float(row["td"]),
                    "td_shift": float(row["td_shift"]),
                }
            )
        previous = current

    events = pd.DataFrame(event_rows)
    jobs = pd.DataFrame(job_rows)
    total_overdue_steps = int((events["active_overdue_jobs"] > 0).sum())
    total_push_steps = int((events["overdue_pushed_later_jobs"] > 0).sum())
    total_push_jobs = int(events["overdue_pushed_later_jobs"].sum())
    total_push_td = float(events["overdue_pushed_later_td_increase"].sum())
    peak = events.loc[events["overdue_pushed_later_td_increase"].idxmax()]
    report = "\n".join(
        [
            f"## {name}",
            f"- Events with active relative overdue jobs: `{total_overdue_steps}` / `{len(events)}`",
            f"- Reschedules that pushed at least one already-overdue job later: `{total_push_steps}`",
            f"- Overdue push-back job occurrences: `{total_push_jobs}`",
            f"- Positive TD increase attributable to those observed finish shifts: `{total_push_td:.2f}`",
            f"- Largest such event: event `{int(peak['event_id'])}`, "
            f"pushed jobs `{int(peak['overdue_pushed_later_jobs'])}`, "
            f"TD increase `{peak['overdue_pushed_later_td_increase']:.2f}`, "
            f"active overdue jobs `{int(peak['active_overdue_jobs'])}`",
        ]
    )
    return events, jobs, report


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, root in CASES.items():
        events, jobs, report = analyze_case(name, root)
        events.to_csv(OUTPUT / f"{name}_overdue_pushback_events.csv", index=False)
        jobs.to_csv(OUTPUT / f"{name}_overdue_pushback_jobs.csv", index=False)
        reports.append(report)
    text = "# Already-Overdue Push-Back Diagnosis\n\n" + "\n\n".join(reports) + "\n"
    (OUTPUT / "overdue_pushback_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
