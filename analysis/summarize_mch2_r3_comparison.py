"""Validate and summarize the five-seed MCh=2/MCh=2-R3 comparison."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path("analysis_results") / "mch2_r3_5s_20261002"

SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1, 2, 3, 4, 5)
METHODS = (
    ("mch2", "HRL_mch2"),
    ("mch2_r3", "HRL_mch2_r3"),
    ("slack0", "Slack<0-PPO"),
)
METHOD_LABELS = dict(METHODS)

DETAIL_FIELDS = (
    "Scenario",
    "Method_Key",
    "Method",
    "Seed",
    "Makespan",
    "Tardiness",
    "Abs_Start_Time_Deviation",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "Stability_Cost",
    "OBJ",
    "OBJ_2",
    "OBJ_3",
    "Elapsed_Time_Sec",
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
    "Action_Total",
    "Config_Path",
    "Checkpoint_Path",
    "Output_Dir",
    "Environment_SHA256",
)

NUMERIC_FIELDS = (
    "Seed",
    "Makespan",
    "Tardiness",
    "Abs_Start_Time_Deviation",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "Stability_Cost",
    "OBJ",
    "OBJ_2",
    "OBJ_3",
    "Elapsed_Time_Sec",
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
    "Action_Total",
)
COUNT_FIELDS = (
    "Seed",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
    "Action_Total",
)

# The first OBJ column is the S-weighted objective, named OBJ in the input CSV.
REPORT_METRICS = (
    ("MK", "Makespan"),
    ("TD", "Tardiness"),
    ("ASD", "Abs_Start_Time_Deviation"),
    ("Flip", "Pair_Flip_Count"),
    ("MCh", "Machine_Change_Count"),
    ("S", "Stability_Cost"),
    ("OBJ_1", "OBJ"),
    ("OBJ_2", "OBJ_2"),
    ("OBJ_3", "OBJ_3"),
    ("Runtime_s", "Elapsed_Time_Sec"),
    ("Releases", "Release_Count"),
    ("HOLD", "HOLD_Count"),
    ("PPO", "PPO_Count"),
    ("Greedy", "Greedy_Count"),
    ("APP", "App_Count"),
    ("ForcedLast", "Forced_Last_Release_Count"),
)

FORMULA_REL_TOL = 1e-9
FORMULA_ABS_TOL = 1e-6


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Comparison root containing results/*.csv and receiving reports.",
    )
    return parser.parse_args(argv)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _error(path: Path, line_number: int, message: str) -> ValueError:
    return ValueError(f"{path}:{line_number}: {message}")


def _parse_number(value: str, *, field: str, path: Path, line_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise _error(path, line_number, f"{field} must be numeric; got {value!r}") from exc
    if not math.isfinite(number):
        raise _error(path, line_number, f"{field} must be finite; got {value!r}")
    if number < 0:
        raise _error(path, line_number, f"{field} must be nonnegative; got {value!r}")
    return number


def _parse_integer(value: str, *, field: str, path: Path, line_number: int) -> int:
    number = _parse_number(value, field=field, path=path, line_number=line_number)
    if not number.is_integer():
        raise _error(path, line_number, f"{field} must be an integer; got {value!r}")
    return int(number)


def _check_close(
    actual: float,
    expected: float,
    *,
    field: str,
    key: tuple[str, str, int],
) -> None:
    if not math.isclose(
        actual,
        expected,
        rel_tol=FORMULA_REL_TOL,
        abs_tol=FORMULA_ABS_TOL,
    ):
        raise ValueError(
            f"{key}: {field}={actual!r} does not match expected {expected!r}"
        )


def _validate_row(row: dict[str, str], *, path: Path, line_number: int, scenario: str) -> tuple[str, str, int]:
    missing_values = [
        field
        for field in DETAIL_FIELDS
        if not (field == "Checkpoint_Path" and row.get("Method_Key") == "slack0")
        if not isinstance(row.get(field), str) or not row[field].strip()
    ]
    if missing_values:
        raise _error(path, line_number, f"missing value(s): {', '.join(missing_values)}")

    if row["Scenario"] != scenario:
        raise _error(path, line_number, f"Scenario must be {scenario!r}; got {row['Scenario']!r}")
    method_key = row["Method_Key"]
    if method_key not in METHOD_LABELS:
        raise _error(path, line_number, f"unknown Method_Key {method_key!r}")
    expected_method = METHOD_LABELS[method_key]
    if row["Method"] != expected_method:
        raise _error(
            path,
            line_number,
            f"Method for {method_key!r} must be {expected_method!r}; got {row['Method']!r}",
        )

    parsed: dict[str, float | int] = {}
    for field in NUMERIC_FIELDS:
        if field in COUNT_FIELDS:
            parsed[field] = _parse_integer(
                row[field], field=field, path=path, line_number=line_number
            )
        else:
            parsed[field] = _parse_number(
                row[field], field=field, path=path, line_number=line_number
            )

    seed = int(parsed["Seed"])
    if seed not in SEEDS:
        raise _error(path, line_number, f"Seed must be one of {SEEDS}; got {seed}")
    key = (scenario, method_key, seed)

    action_counts = sum(int(parsed[field]) for field in ("HOLD_Count", "PPO_Count", "Greedy_Count", "App_Count"))
    if int(parsed["Action_Total"]) != 160:
        raise _error(path, line_number, f"Action_Total must be 160; got {row['Action_Total']!r}")
    if action_counts != 160:
        raise _error(
            path,
            line_number,
            "HOLD_Count + PPO_Count + Greedy_Count + App_Count "
            f"must be 160; got {action_counts}",
        )

    stability_cost = (
        0.001 * float(parsed["Abs_Start_Time_Deviation"])
        + 0.1 * float(parsed["Pair_Flip_Count"])
        + 2.0 * float(parsed["Machine_Change_Count"])
    )
    _check_close(
        float(parsed["Stability_Cost"]),
        stability_cost,
        field="Stability_Cost",
        key=key,
    )
    base_objective = 0.5 * float(parsed["Makespan"]) + 0.5 * float(parsed["Tardiness"])
    for field, multiplier in (("OBJ", 1.0), ("OBJ_2", 2.0), ("OBJ_3", 3.0)):
        _check_close(
            float(parsed[field]),
            base_objective + multiplier * stability_cost,
            field=field,
            key=key,
        )
    return key


def read_result_file(path: Path, scenario: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        actual_fields = reader.fieldnames or []
        missing_fields = [field for field in DETAIL_FIELDS if field not in actual_fields]
        if missing_fields:
            raise ValueError(f"{path}: missing required field(s): {', '.join(missing_fields)}")
        rows = list(reader)

    expected_rows = len(SEEDS) * len(METHODS)
    if len(rows) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows; found {len(rows)}")
    seen: set[tuple[str, str, int]] = set()
    for offset, row in enumerate(rows, start=2):
        key = _validate_row(row, path=path, line_number=offset, scenario=scenario)
        if key in seen:
            raise _error(path, offset, f"duplicate key {key}")
        seen.add(key)
    expected = {(scenario, method_key, seed) for method_key, _ in METHODS for seed in SEEDS}
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        problems = []
        if missing:
            problems.append(f"missing keys {missing}")
        if extra:
            problems.append(f"unexpected keys {extra}")
        raise ValueError(f"{path}: {'; '.join(problems)}")
    return rows


def load_results(output_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for scenario in SCENARIOS:
        rows.extend(read_result_file(output_root / "results" / f"{scenario}.csv", scenario))

    expected = {
        (scenario, method_key, seed)
        for scenario in SCENARIOS
        for method_key, _ in METHODS
        for seed in SEEDS
    }
    actual = {(row["Scenario"], row["Method_Key"], int(row["Seed"])) for row in rows}
    if len(actual) != len(rows) or actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Expected exact full set of 45 keys; missing={missing}, extra={extra}")

    by_case: dict[tuple[str, int], set[str]] = {}
    for row in rows:
        case = (row["Scenario"], int(row["Seed"]))
        by_case.setdefault(case, set()).add(row["Environment_SHA256"])
    mismatched = {case: hashes for case, hashes in by_case.items() if len(hashes) != 1}
    if mismatched:
        raise ValueError(
            "Environment_SHA256 must match across methods for each scenario/seed: "
            f"{mismatched}"
        )

    scenario_order = {scenario: index for index, scenario in enumerate(SCENARIOS)}
    method_order = {method_key: index for index, (method_key, _) in enumerate(METHODS)}
    return sorted(
        rows,
        key=lambda row: (
            scenario_order[row["Scenario"]],
            method_order[row["Method_Key"]],
            int(row["Seed"]),
        ),
    )


def _numeric_value(row: dict[str, str], field: str) -> float:
    return float(row[field])


def _group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["Scenario"], row["Method_Key"]), []).append(row)
    return grouped


def _write_csv(path: Path, fieldnames: tuple[str, ...] | list[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_detail(output_root: Path, rows: list[dict[str, str]]) -> Path:
    path = output_root / "all_seed_results.csv"
    _write_csv(path, DETAIL_FIELDS, rows)
    return path


def summarize_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped = _group_rows(rows)
    output: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        for method_key, method_label in METHODS:
            group = grouped[(scenario, method_key)]
            if len(group) != len(SEEDS):
                raise ValueError(
                    f"Expected {len(SEEDS)} rows for {scenario}/{method_key}; found {len(group)}"
                )
            summary: dict[str, object] = {"Scenario": scenario, "Method": method_label}
            for label, field in REPORT_METRICS:
                values = [_numeric_value(row, field) for row in group]
                summary[f"{label}_Mean"] = statistics.fmean(values)
                summary[f"{label}_Std"] = statistics.pstdev(values)
            output.append(summary)
    return output


def write_summary(output_root: Path, rows: list[dict[str, str]]) -> Path:
    path = output_root / "summary_statistics.csv"
    fields = ["Scenario", "Method"]
    for label, _ in REPORT_METRICS:
        fields.extend((f"{label}_Mean", f"{label}_Std"))
    _write_csv(path, fields, summarize_rows(rows))
    return path


def _format_cell(mean: float, std: float) -> str:
    return f"{mean:.2f} ({std:.2f})"


def _table_rows(rows: list[dict[str, str]], scenario: str) -> list[dict[str, str]]:
    grouped = _group_rows(rows)
    output: list[dict[str, str]] = []
    for method_key, method_label in METHODS:
        group = grouped[(scenario, method_key)]
        table_row = {"Method": method_label}
        for label, field in REPORT_METRICS:
            values = [_numeric_value(row, field) for row in group]
            table_row[label] = _format_cell(statistics.fmean(values), statistics.pstdev(values))
        output.append(table_row)
    return output


def write_tables(output_root: Path, rows: list[dict[str, str]]) -> list[Path]:
    table_root = output_root / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    fields = ["Method", *(label for label, _ in REPORT_METRICS)]
    paths: list[Path] = []
    for scenario in SCENARIOS:
        table_rows = _table_rows(rows, scenario)
        csv_path = table_root / f"{scenario}_table.csv"
        _write_csv(csv_path, fields, table_rows)
        paths.append(csv_path)

        md_path = table_root / f"{scenario}_table.md"
        with md_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(f"# {scenario} comparison\n\n")
            handle.write("Each cell is mean (population standard deviation) over seeds 1-5.\n\n")
            handle.write("| " + " | ".join(fields) + " |\n")
            handle.write("| " + " | ".join("---" for _ in fields) + " |\n")
            for row in table_rows:
                handle.write("| " + " | ".join(row[field] for field in fields) + " |\n")
        paths.append(md_path)
    return paths


def write_readme(output_root: Path) -> Path:
    path = output_root / "README.md"
    path.write_text(
        "# MCh=2 / MCh=2-R3 comparison\n\n"
        "This directory contains validated summaries for `baseline`, `urgent`, and "
        "`burst_cluster`. Each scenario has five paired seeds (1-5) and three methods: "
        "`HRL_mch2`, `HRL_mch2_r3`, and `Slack<0-PPO`.\n\n"
        "## Inputs and outputs\n\n"
        "The input files are `results/baseline.csv`, `results/urgent.csv`, and "
        "`results/burst_cluster.csv`. `all_seed_results.csv` preserves the full raw "
        "detail values and is ordered by scenario, method, then seed. "
        "`summary_statistics.csv` reports numeric means and population standard deviations. "
        "The files under `tables/` use short metric labels and display each cell as "
        "`mean (std)` to two decimal places, including counts. ASD is shown in its raw "
        "units with no thousands scaling. `Runtime_s` is elapsed wall time measured "
        "while the three scenario processes run in parallel, not isolated solver timing.\n\n"
        "`Output_Dir` in the detailed CSV points to each run's output directory; use it "
        "to locate and link the corresponding release log (normally the single "
        "`*_ppo_release_log.csv` in that directory). `Checkpoint_Path` records the "
        "latest checkpoints used on Oct 2, 2026.\n\n"
        "## Validation and formulas\n\n"
        "The summarizer requires the exact 45 `(scenario, method, seed)` keys, finite "
        "nonnegative KPI values, 160 total actions, and identical `Environment_SHA256` "
        "values across methods for every scenario/seed pair. The stability term and "
        "objectives are checked as follows:\n\n"
        "- `S = .001*ASD + .1*Flip + 2*MCh`\n"
        "- `OBJ_1 = .5*MK + .5*TD + S`\n"
        "- `OBJ_2 = .5*MK + .5*TD + 2*S`\n"
        "- `OBJ_3 = .5*MK + .5*TD + 3*S`\n\n"
        "All methods evaluate the high-level decision at every arrival. The current "
        "Slack<0 rule is `buffer nonempty&&(plain min slack<0 OR any machine no "
        "unstarted op)`. The comparison uses swap0/0. This summarizer creates no "
        "plots or workbooks. Means and standard deviations are computed over seeds "
        "1-5 using the population standard deviation.\n",
        encoding="utf-8",
    )
    return path


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    output_root = resolve_path(args.output_root)
    rows = load_results(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    detail_path = write_detail(output_root, rows)
    summary_path = write_summary(output_root, rows)
    table_paths = write_tables(output_root, rows)
    readme_path = write_readme(output_root)
    print(f"[DETAIL] {detail_path}")
    print(f"[SUMMARY] {summary_path}")
    for path in table_paths:
        print(f"[TABLE] {path}")
    print(f"[README] {readme_path}")


if __name__ == "__main__":
    main()
