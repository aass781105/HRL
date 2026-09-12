"""Export insertion benchmark rows into a method-by-case comparison CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


METHOD_LABELS = {
    "greedy_insertion": "Greedy insertion",
    "tabu_insertion": "Tabu Search insertion",
    "ga_insertion": "GA insertion",
    "inc_multistart_order_local": "Order Local",
    "inc_multistart_oldtd_local": "Old-TD Local",
    "inc_multistart_diverse_beam2_local": "Diverse Beam-2",
    "full_ppo_reference": "Reference PPO",
}


def _format_cell(row: dict[str, str]) -> str:
    if int(row["feasible"]) == 0:
        return "infeasible"
    return (
        f"{float(row['mk_after']):.0f} / "
        f"{float(row['td_total_after']):.1f} / "
        f"{float(row['runtime_ms']):.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Benchmark result directory containing summary.csv")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    summary_path = run_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing benchmark summary: {summary_path}")

    with summary_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            {
                **row,
                "method": "greedy_insertion" if row["method"] == "insertion" else row["method"],
            }
            for row in csv.DictReader(handle)
        ]

    selected = [row for row in rows if row["method"] in METHOD_LABELS]
    by_case_method = {(row["case_id"], row["method"]): row for row in selected}
    cases = {row["case_id"]: row for row in selected}
    present = {row["method"] for row in selected}
    methods = [method for method in METHOD_LABELS if method in present]
    if not methods:
        raise ValueError("No supported method rows found.")

    missing = [
        f"{case_id}:{method}"
        for case_id in cases
        for method in methods
        if (case_id, method) not in by_case_method
    ]
    if missing:
        raise ValueError(f"Missing method rows: {', '.join(missing[:10])}")

    due_order = {"urgent": 0, "normal": 1}
    ordered_cases = sorted(
        cases.values(),
        key=lambda row: (
            int(row["seed"]),
            int(row["new_jobs"]),
            due_order.get(row["due_group"].lower(), 99),
        ),
    )
    output_rows = []
    for row in ordered_cases:
        case_id = row["case_id"]
        output = {
            "Case": (
                f"seed{int(row['seed'])} / new{int(row['new_jobs'])} / "
                f"{row['due_group'].title()}"
            )
        }
        for method in methods:
            label = METHOD_LABELS[method]
            output[label] = _format_cell(by_case_method[(case_id, method)])
        output_rows.append(output)

    output_path = args.output.resolve() if args.output else run_dir / "case_comparison_wide.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Case", *(METHOD_LABELS[method] for method in methods)])
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"[DONE] cases={len(output_rows)} output={output_path}")


if __name__ == "__main__":
    main()
