"""Select representative Gantt charts from an urgent insertion benchmark run."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median


REPORT_METHODS = (
    "full_ppo_reference",
    "full_ppo_stability",
    "inc_all",
    "inc_dual_local",
    "greedy_insertion",
    "frontier2",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {
                **row,
                "method": "greedy_insertion" if row["method"] == "insertion" else row["method"],
            }
            for row in csv.DictReader(handle)
        ]


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def redraw_gantt(
    path: Path,
    case_id: str,
    rows: list[dict[str, str]],
    t_cut: float,
    init_jobs: int,
) -> None:
    """Redraw one existing case and outline only newly inserted jobs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    method_order = [
        "before",
        "inc_all",
        "inc_dual_local",
        "greedy_insertion",
        "frontier2",
        "full_ppo_reference",
        "full_ppo_stability",
    ]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    methods = [method for method in method_order if method in grouped]
    methods.extend(method for method in grouped if method not in methods)
    n_machines = max(int(row["machine"]) for row in rows) + 1

    fig, axes = plt.subplots(
        len(methods),
        1,
        figsize=(18, max(8, 3.2 * len(methods))),
        sharex=True,
    )
    if len(methods) == 1:
        axes = [axes]
    colors = plt.get_cmap("tab20")
    for ax, method in zip(axes, methods):
        for row in grouped[method]:
            start = float(row["start"])
            duration = max(0.01, float(row["end"]) - start)
            jid = int(row["job_id"])
            is_old = as_bool(row.get("is_old", int(jid < init_jobs)))
            ax.barh(
                int(row["machine"]),
                duration,
                left=start,
                height=0.75,
                color=colors(jid % 20),
                alpha=0.45 if as_bool(row.get("locked", False)) else 0.85,
                edgecolor="none" if is_old else "black",
                linewidth=0.0 if is_old else 1.25,
            )
        ax.axvline(float(t_cut), color="black", linestyle="--", linewidth=1.0)
        ax.set_ylabel("M")
        ax.set_yticks(range(n_machines))
        ax.set_title("Initial schedule" if method == "before" else method)
        ax.grid(axis="x", alpha=0.25)
    axes[-1].set_xlabel("Absolute time")
    fig.suptitle(f"Urgent insertion benchmark | {case_id} | t_cut={t_cut:.2f}")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def representative_case(
    case_groups: list[list[dict[str, str]]],
) -> dict[str, str]:
    reference = [
        row
        for case_rows in case_groups
        for row in case_rows
        if row["method"] == "full_ppo_reference"
    ]
    if not reference:
        raise ValueError("Missing full_ppo_reference row for a case group")
    target = median(as_float(row, "td_total_after") for row in reference)
    return min(
        reference,
        key=lambda row: abs(as_float(row, "td_total_after") - target),
    )


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "representative_gantt").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(run_dir / "summary.csv")
    by_case: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], []).append(row)
    detail_rows = read_rows(run_dir / "schedule_details.csv")
    details_by_case: dict[str, list[dict[str, str]]] = {}
    for row in detail_rows:
        details_by_case.setdefault(row["case_id"], []).append(row)

    selected: list[dict[str, str]] = []
    for new_jobs in (1, 3, 5):
        for due_group in ("normal", "urgent"):
            candidates = [
                case_rows
                for case_rows in by_case.values()
                if case_rows[0]["new_jobs"] == str(new_jobs)
                and case_rows[0]["due_group"] == due_group
            ]
            if not candidates:
                raise ValueError(
                    f"No cases found for new_jobs={new_jobs}, due_group={due_group}"
                )
            reference_row = representative_case(candidates)
            case_id = reference_row["case_id"]
            if case_id not in details_by_case:
                raise FileNotFoundError(
                    f"No schedule details found for representative case: {case_id}"
                )

            case_rows = by_case[case_id]
            values = {row["method"]: row for row in case_rows}
            destination = output_dir / f"new{new_jobs}_{due_group}_{case_id}.png"
            redraw_gantt(
                destination,
                case_id,
                details_by_case[case_id],
                float(reference_row["t_cut"]),
                int(reference_row["init_jobs"]),
            )
            selected_row = {
                "new_jobs": str(new_jobs),
                "due_group": due_group,
                "case_id": case_id,
                "selection_rule": "reference PPO td_total_after closest to group median",
                "gantt_path": str(destination),
            }
            for method in REPORT_METHODS:
                row = values[method]
                label = {
                    "full_ppo_reference": "reference_ppo",
                    "full_ppo_stability": "stability_ppo",
                    "inc_all": "inc_all",
                    "inc_dual_local": "inc_dual_local",
                    "greedy_insertion": "greedy_insertion",
                    "frontier2": "frontier2",
                }[method]
                selected_row[f"{label}_mk"] = row["mk_after"]
                selected_row[f"{label}_td"] = row["td_total_after"]
                selected_row[f"{label}_flip"] = row["old_flip_count"]
                selected_row[f"{label}_mchg"] = row["old_machine_change_count"]
            selected.append(selected_row)

    csv_path = output_dir / "representative_cases.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)

    md_path = output_dir / "representative_gantt.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Representative Gantt Charts\n\n")
        handle.write(
            "Selection rule: for each `(new_jobs, due_group)` pair, select the "
            "case whose Reference PPO `td_total_after` is closest to that group median.\n\n"
        )
        for row in selected:
            handle.write(
                f"- `{row['new_jobs']}` new jobs, `{row['due_group']}`: "
                f"`{Path(row['gantt_path']).name}`\n"
            )

    print(f"[DONE] selected={len(selected)}")
    print(f"[DONE] output={output_dir}")
    print(f"[DONE] csv={csv_path}")
    print(f"[DONE] markdown={md_path}")


if __name__ == "__main__":
    main()
