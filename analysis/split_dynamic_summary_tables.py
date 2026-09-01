"""Split a dynamic lower/upper summary into scenario-policy comparison CSVs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


METRICS = (
    ("MK", "makespan", "int"),
    ("TD", "total_tardiness", "int"),
    ("flip", "pair_flip_count", "int"),
    ("mchg", "machine_change_count", "int"),
    ("rel_count", "release_count", "int"),
)
LOWER_LABELS = {
    "reference": "舊PPO",
    "stability": "穩定性PPO",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one seed-row CSV for every scenario and upper policy."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "test_results/dynamic_lower_upper_240_20260829_141734/"
            "dynamic_lower_upper_240_summary.csv"
        ),
        help="Dynamic summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <input parent>/scenario_policy_tables.",
    )
    return parser.parse_args()


def format_value(raw_value: str, value_type: str) -> str:
    value = float(raw_value)
    if value_type == "int":
        return str(int(round(value)))
    return f"{value:.3f}"


def table_label(scenario: str, upper_policy: str) -> str:
    scenario_label = scenario.replace("_", " ").title()
    policy_label = "PPO" if upper_policy == "ppo" else upper_policy
    return f"{scenario_label}\n{policy_label}"


def write_merged_xlsx(csv_path: Path, xlsx_path: Path) -> None:
    """Create a view-friendly workbook with two-level merged metric headers."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "results"
    sheet.sheet_view.showGridLines = False

    for row_index, row in enumerate(rows, start=1):
        for column_index, value in enumerate(row, start=1):
            cell = sheet.cell(row=row_index, column=column_index)
            if row_index >= 3:
                if column_index == 1:
                    cell.value = int(value) if value.isdigit() else value
                else:
                    cell.value = int(round(float(value)))
                    cell.number_format = "0"
            else:
                cell.value = value

    sheet.merge_cells("A1:A2")
    for start_column in (2, 4, 6, 8, 10):
        end_column = start_column + 1
        sheet.merge_cells(
            start_row=1,
            start_column=start_column,
            end_row=1,
            end_column=end_column,
        )

    header_fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    subheader_fill = PatternFill(fill_type="solid", fgColor="EEF5FB")
    for row_index in (1, 2):
        for cell in sheet[row_index]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
            cell.fill = header_fill if row_index == 1 else subheader_fill

    for row in sheet.iter_rows(min_row=3):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for cell in sheet[sheet.max_row]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(fill_type="solid", fgColor="FFF2CC")

    column_widths = {
        "A": 10,
        "B": 14,
        "C": 16,
        "D": 14,
        "E": 16,
        "F": 12,
        "G": 14,
        "H": 12,
        "I": 14,
        "J": 14,
        "K": 16,
    }
    for column, width in column_widths.items():
        sheet.column_dimensions[column].width = width

    sheet.row_dimensions[1].height = 24
    sheet.row_dimensions[2].height = 22
    sheet.freeze_panes = "B3"
    sheet.auto_filter.ref = f"A2:K{sheet.max_row}"
    workbook.save(xlsx_path)


def build_tables(
    input_path: Path,
    output_dir: Path,
    xlsx_output_dir: Path,
) -> tuple[list[Path], list[Path]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No data rows found in {input_path}")

    grouped: dict[tuple[str, str, int], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        if row.get("status") != "success":
            raise ValueError(
                f"Non-success row found: scenario={row.get('scenario')} "
                f"upper_policy={row.get('upper_policy')} seed={row.get('seed')}"
            )

        scenario = row["scenario"]
        upper_policy = row["upper_policy"]
        seed = int(row["seed"])
        lower_ppo = row["lower_ppo"]
        if lower_ppo not in LOWER_LABELS:
            raise ValueError(f"Unexpected lower PPO value: {lower_ppo}")
        key = (scenario, upper_policy, seed)
        if lower_ppo in grouped[key]:
            raise ValueError(f"Duplicate row for {key} / {lower_ppo}")
        grouped[key][lower_ppo] = row

    scenarios = sorted({key[0] for key in grouped})
    upper_policies = sorted({key[1] for key in grouped})
    seeds = sorted({key[2] for key in grouped})
    expected_rows = len(scenarios) * len(upper_policies) * len(seeds) * len(LOWER_LABELS)
    if len(rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} complete rows, found {len(rows)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    xlsx_output_dir.mkdir(parents=True, exist_ok=True)
    generated_csv: list[Path] = []
    generated_xlsx: list[Path] = []
    for scenario in scenarios:
        for upper_policy in upper_policies:
            output_path = output_dir / f"{scenario}_{upper_policy}.csv"
            header_top = [table_label(scenario, upper_policy)]
            header_bottom = [""]
            for metric_label, _, _ in METRICS:
                header_top.extend([metric_label, metric_label])
                header_bottom.extend([LOWER_LABELS["reference"], LOWER_LABELS["stability"]])

            with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header_top)
                writer.writerow(header_bottom)
                seed_rows: list[dict[str, dict[str, str]]] = []
                for seed in seeds:
                    lower_rows = grouped[(scenario, upper_policy, seed)]
                    missing = set(LOWER_LABELS) - set(lower_rows)
                    if missing:
                        raise ValueError(
                            f"Missing lower PPO rows for {scenario}/{upper_policy}/seed{seed}: "
                            f"{sorted(missing)}"
                        )

                    output_row = [str(seed)]
                    for _, source_column, value_type in METRICS:
                        for lower_ppo in ("reference", "stability"):
                            output_row.append(
                                format_value(lower_rows[lower_ppo][source_column], value_type)
                            )
                    writer.writerow(output_row)
                    seed_rows.append(lower_rows)

                average_row = ["平均"]
                for _, source_column, value_type in METRICS:
                    for lower_ppo in ("reference", "stability"):
                        values = [
                            float(lower_rows[lower_ppo][source_column])
                            for lower_rows in seed_rows
                        ]
                        average_row.append(
                            format_value(str(sum(values) / len(values)), value_type)
                        )
                writer.writerow(average_row)
            generated_csv.append(output_path)

            xlsx_path = xlsx_output_dir / f"{scenario}_{upper_policy}.xlsx"
            write_merged_xlsx(output_path, xlsx_path)
            generated_xlsx.append(xlsx_path)

    return generated_csv, generated_xlsx


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_path.parent / "scenario_policy_tables"
    )
    xlsx_output_dir = output_dir.parent / f"{output_dir.name}_xlsx"
    generated_csv, generated_xlsx = build_tables(
        input_path,
        output_dir,
        xlsx_output_dir,
    )
    print(
        f"Generated {len(generated_csv)} CSV and "
        f"{len(generated_xlsx)} XLSX tables"
    )
    print(f"CSV directory: {output_dir}")
    print(f"XLSX directory: {xlsx_output_dir}")
    for path in generated_csv + generated_xlsx:
        print(path)


if __name__ == "__main__":
    main()
