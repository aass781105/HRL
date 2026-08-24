"""Diagnose job-level tardiness concentration in selected dynamic runs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_CASES = {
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


def _details_number(path: Path) -> int:
    match = re.search(r"details_r(\d+)_", path.name)
    return int(match.group(1)) if match else -1


def _job_table(path: Path, sim_time: float) -> pd.DataFrame:
    rows = pd.read_csv(path)
    required = {
        "job",
        "op",
        "start",
        "end",
        "duration",
        "arrive_time",
        "due_date",
        "is_urgent",
        "due_date_k",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    rows["job"] = pd.to_numeric(rows["job"], errors="raise").astype(int)
    for column in (
        "start",
        "end",
        "duration",
        "arrive_time",
        "due_date",
        "due_date_k",
    ):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["is_urgent"] = pd.to_numeric(rows["is_urgent"], errors="coerce").fillna(0)

    grouped = rows.groupby("job", sort=True)
    jobs = grouped.agg(
        finish=("end", "max"),
        due=("due_date", "first"),
        arrive=("arrive_time", "first"),
        urgent=("is_urgent", "max"),
        due_k=("due_date_k", "first"),
        op_count=("op", "nunique"),
        total_work=("duration", "sum"),
        first_start=("start", "min"),
    ).reset_index()
    done = grouped["end"].apply(lambda values: int((values <= sim_time + 1e-8).sum()))
    jobs["done_ops"] = jobs["job"].map(done).fillna(0).astype(int)
    jobs["future_ops"] = (jobs["op_count"] - jobs["done_ops"]).clip(lower=0)
    rows["future_duration"] = np.where(
        rows["end"] > sim_time + 1e-8, rows["duration"], 0.0
    )
    future_work = rows.groupby("job")["future_duration"].sum()
    jobs["future_work"] = jobs["job"].map(future_work).fillna(0.0)
    jobs["td"] = (jobs["finish"] - jobs["due"]).clip(lower=0.0)
    jobs["overdue"] = (jobs["td"] > 1e-8).astype(int)
    jobs["origin"] = np.where(jobs["arrive"] <= 1e-8, "initial", "arrived")
    jobs["urgent"] = (jobs["urgent"] > 0.5).astype(int)
    jobs["relative_slack_at_arrival"] = (
        jobs["due"] - jobs["arrive"] - jobs["total_work"]
    )
    jobs["case_time"] = float(sim_time)
    return jobs


def _event_rows(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_paths = sorted(root.glob("*_release_log.csv"))
    if not log_paths:
        raise FileNotFoundError(f"No release log under {root}")
    release_log = pd.read_csv(log_paths[0])
    event_ids = pd.to_numeric(release_log["Event_ID"], errors="coerce")
    release_log = release_log.loc[event_ids.notna()].copy().reset_index(drop=True)
    release_log["Event_ID"] = event_ids.loc[event_ids.notna()].astype(int).to_numpy()

    detail_paths = sorted(root.glob("details_*.csv"), key=_details_number)
    if len(detail_paths) != len(release_log):
        raise RuntimeError(
            f"{root}: {len(detail_paths)} detail files but "
            f"{len(release_log)} numeric release rows"
        )

    event_rows = []
    final_jobs = None
    for detail_path, (_, release) in zip(detail_paths, release_log.iterrows()):
        sim_time = float(release["Release_Time"])
        jobs = _job_table(detail_path, sim_time)
        td = jobs["td"]
        global_td = float(release["Global_Total_Tardiness"])
        event_rows.append(
            {
                "detail": detail_path.name,
                "event_id": int(release["Event_ID"]),
                "sim_time": sim_time,
                "global_td": global_td,
                "recomputed_td": float(td.sum()),
                "job_count": int(len(jobs)),
                "overdue_jobs": int(jobs["overdue"].sum()),
                "active_jobs": int((jobs["future_ops"] > 0).sum()),
                "current_overdue_active_jobs": int(
                    ((jobs["future_ops"] > 0) & (jobs["due"] < sim_time)).sum()
                ),
                "current_overdue_active_ratio": float(
                    ((jobs["future_ops"] > 0) & (jobs["due"] < sim_time)).sum()
                    / max(1, (jobs["future_ops"] > 0).sum())
                ),
                "active_negative_slack_jobs": int(
                    (
                        (jobs["future_ops"] > 0)
                        & ((jobs["due"] - sim_time - jobs["future_work"]) < 0)
                    ).sum()
                ),
                "active_min_slack": float(
                    (
                        jobs.loc[jobs["future_ops"] > 0, "due"]
                        - sim_time
                        - jobs.loc[jobs["future_ops"] > 0, "future_work"]
                    ).min()
                    if (jobs["future_ops"] > 0).any()
                    else 0.0
                ),
                "urgent_jobs": int(jobs["urgent"].sum()),
                "urgent_overdue_jobs": int(
                    ((jobs["urgent"] == 1) & (jobs["overdue"] == 1)).sum()
                ),
                "urgent_td": float(jobs.loc[jobs["urgent"] == 1, "td"].sum()),
                "arrived_td": float(jobs.loc[jobs["origin"] == "arrived", "td"].sum()),
                "initial_td": float(jobs.loc[jobs["origin"] == "initial", "td"].sum()),
                "top1_td": float(td.nlargest(1).sum()),
                "top5_td": float(td.nlargest(5).sum()),
                "top10_td": float(td.nlargest(10).sum()),
                "max_td": float(td.max()),
                "mean_overdue_td": float(td[td > 0].mean()) if (td > 0).any() else 0.0,
                "min_relative_slack": float(jobs["relative_slack_at_arrival"].min()),
            }
        )
        final_jobs = jobs

    events = pd.DataFrame(event_rows)
    events["td_delta"] = events["global_td"].diff().fillna(events["global_td"])
    events["top1_share"] = np.divide(
        events["top1_td"], events["global_td"],
        out=np.zeros(len(events), dtype=float),
        where=events["global_td"].to_numpy() > 1e-8,
    )
    events["top10_share"] = np.divide(
        events["top10_td"], events["global_td"],
        out=np.zeros(len(events), dtype=float),
        where=events["global_td"].to_numpy() > 1e-8,
    )
    return events, final_jobs


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def analyze_case(name: str, root: Path, output_dir: Path) -> str:
    events, jobs = _event_rows(root)
    jobs = jobs.sort_values(["td", "job"], ascending=[False, True]).reset_index(drop=True)
    events.insert(0, "case", name)
    jobs.insert(0, "case", name)
    events.to_csv(output_dir / f"{name}_event_td.csv", index=False)
    jobs.to_csv(output_dir / f"{name}_final_job_td.csv", index=False)

    final = jobs
    final_td = float(final["td"].sum())
    urgent_td = float(final.loc[final["urgent"] == 1, "td"].sum())
    arrived_td = float(final.loc[final["origin"] == "arrived", "td"].sum())
    overdue = final[final["overdue"] == 1]
    top = final.head(10)
    max_event = events.loc[events["td_delta"].idxmax()]
    first_1k = events.loc[events["global_td"] >= 1000]
    first_1k_text = (
        f"event {int(first_1k.iloc[0]['event_id'])} "
        f"(t={_fmt(first_1k.iloc[0]['sim_time'])})"
        if not first_1k.empty else "not reached"
    )

    lines = [
        f"## {name}",
        f"- Source: `{root}`",
        f"- Final TD: `{_fmt(final_td)}`; final jobs: `{len(final)}`; "
        f"overdue jobs: `{int(final['overdue'].sum())}`",
        f"- Urgent TD: `{_fmt(urgent_td)}` "
        f"({_fmt(100.0 * urgent_td / final_td if final_td else 0.0)}% of TD)",
        f"- Arrived-job TD: `{_fmt(arrived_td)}` "
        f"({_fmt(100.0 * arrived_td / final_td if final_td else 0.0)}% of TD)",
        f"- Max TD increase: event `{int(max_event['event_id'])}` at "
        f"t=`{_fmt(max_event['sim_time'])}`, delta=`{_fmt(max_event['td_delta'])}`, "
        f"global TD=`{_fmt(max_event['global_td'])}`, "
        f"active overdue ratio=`{100.0 * max_event['current_overdue_active_ratio']:.1f}%`, "
        f"active min slack=`{_fmt(max_event['active_min_slack'])}`",
        f"- First global TD >= 1000: {first_1k_text}",
        "- Final TD concentration:",
        f"  - top 1 job: `{_fmt(top.head(1)['td'].sum())}` "
        f"({_fmt(100.0 * top.head(1)['td'].sum() / final_td if final_td else 0.0)}%)",
        f"  - top 5 jobs: `{_fmt(top.head(5)['td'].sum())}` "
        f"({_fmt(100.0 * top.head(5)['td'].sum() / final_td if final_td else 0.0)}%)",
        f"  - top 10 jobs: `{_fmt(top.head(10)['td'].sum())}` "
        f"({_fmt(100.0 * top.head(10)['td'].sum() / final_td if final_td else 0.0)}%)",
        "- Top final job contributors:",
    ]
    for _, row in top.iterrows():
        lines.append(
            f"  - job {int(row['job'])}: TD={_fmt(row['td'])}, "
            f"due={_fmt(row['due'])}, finish={_fmt(row['finish'])}, "
            f"arrive={_fmt(row['arrive'])}, k={_fmt(row['due_k'])}, "
            f"urgent={int(row['urgent'])}, origin={row['origin']}, "
            f"ops={int(row['op_count'])}, future_ops={int(row['future_ops'])}, "
            f"slack_at_arrival={_fmt(row['relative_slack_at_arrival'])}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="analysis_results/dynamic_td_diagnosis_20260824")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, root in DEFAULT_CASES.items():
        sections.append(analyze_case(name, root, output_dir))
    report = "# Dynamic TD Diagnosis\n\n" + "\n\n".join(sections) + "\n"
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"[OUTPUT] {output_dir}")


if __name__ == "__main__":
    main()
