"""Compare HLPPO, current Slack<0 gate, and fixed PPO release cadences.

All policies are evaluated on paired baseline environments for the same seeds.
The cadence policies execute PPO at arrival IDs N, 2N, ... and HOLD otherwise.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_baseline_mch2.yml"
DEFAULT_HIGH_LEVEL_WEIGHT = (
    PROJECT_ROOT / "trained_weights" / "high_level" / "HLPPO_mch2s_baseline.pth"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "analysis_results" / "hrl_vs_ppo_cadence_mch2s_baseline_5seeds"
)
METHODS = (
    ("hrl", "HRL"),
    ("slack0", "Slack<0 or no future machine work"),
    ("every_arrival", "PPO every arrival"),
    ("every_5", "PPO every 5 arrivals"),
    ("every_10", "PPO every 10 arrivals"),
    ("every_15", "PPO every 15 arrivals"),
    ("every_20", "PPO every 20 arrivals"),
)
ACTION_LABELS = {0: "HOLD", 1: "PPO", 2: "Greedy", 3: "App"}
METRIC_FIELDS = (
    "Makespan",
    "Tardiness",
    "Abs_Start_Time_Deviation",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "OBJ",
    "Elapsed_Time_Sec",
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
)
METRIC_LABELS = {
    "Makespan": "MK",
    "Tardiness": "TD",
    "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip",
    "Machine_Change_Count": "MCh",
    "OBJ": "OBJ",
    "Elapsed_Time_Sec": "Runtime_s",
    "Release_Count": "Releases",
    "HOLD_Count": "HOLD",
    "PPO_Count": "PPO",
    "Greedy_Count": "Greedy",
    "App_Count": "APP",
    "Forced_Last_Release_Count": "ForcedLast",
}
COUNT_FIELDS = {
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--high-level-weight", type=Path, default=DEFAULT_HIGH_LEVEL_WEIGHT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--rerun-methods",
        nargs="+",
        choices=tuple(key for key, _ in METHODS),
        default=[],
        help="Rerun selected methods while retaining other completed rows.",
    )
    parser.add_argument("--greedy-swap-candidates", type=int, default=50)
    parser.add_argument("--greedy-swap-passes", type=int, default=50)
    parser.add_argument("--plot-reschedules", action="store_true")
    parser.add_argument("--device", default="", help="Optional device override, e.g. cpu or cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--recount-only",
        action="store_true",
        help="Rebuild action-selection counts and summary tables from existing release logs.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def import_project_modules(config_path: Path, device: str):
    # params.py parses process arguments during import.
    sys.argv = [sys.argv[0], "--config", str(config_path.resolve())]
    if device:
        sys.argv.extend(["--device", device])
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import hrl_main  # noqa: WPS433,E402
    from params import configs  # noqa: WPS433,E402

    return hrl_main, configs


def method_settings(method_key: str) -> tuple[str, int | None]:
    if method_key == "hrl":
        return "ppo", None
    if method_key == "slack0":
        return "slack_threshold", None
    if method_key == "every_arrival":
        return "always_ppo", None
    if method_key == "every_5":
        return "fixed_cadence_ppo", 5
    if method_key == "every_10":
        return "fixed_cadence_ppo", 10
    if method_key == "every_15":
        return "fixed_cadence_ppo", 15
    if method_key == "every_20":
        return "fixed_cadence_ppo", 20
    raise ValueError(f"Unknown method: {method_key}")


def configure_run(
    configs: Any,
    *,
    method_key: str,
    seed: int,
    high_level_weight: Path,
    run_root: Path,
    greedy_swap_candidates: int,
    greedy_swap_passes: int,
    plot_reschedules: bool,
) -> None:
    gate_policy, cadence = method_settings(method_key)
    configs.hl_env_scenario = "baseline"
    configs.hl_env_scenario_resolved = ""
    configs.event_seed = int(seed)
    configs.eval_seed = int(seed)
    configs.hl_action_mode = "lower_methods"
    configs.hl_gate_policy = gate_policy
    configs.hl_gate_decision_interval = 1
    configs.hl_gate_cadence = int(cadence or 5)
    configs.hl_buffer_slack_release_threshold = 0.0
    configs.hl_ppo_model_path = str(high_level_weight)
    configs.hl_ppo_name = "eval"
    configs.greedy_swap_candidates = int(greedy_swap_candidates)
    configs.greedy_swap_passes = int(greedy_swap_passes)
    configs.hl_eval_action_selection = "greedy"
    configs.ll_eval_action_selection = "greedy"
    configs.ll_rollout_k = 1
    configs.scheduler_type = "PPO"
    configs.fast_mode = not plot_reschedules
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.main_sample_runs = 1
    configs.eval_runs_per_instance = 1
    configs.plot_global_dir = str(run_root)
    configs.plot_run_name = f"baseline_{method_key}_seed{int(seed):03d}"


def action_counts(output_dir: Path) -> tuple[Counter[str], int]:
    logs = sorted(output_dir.glob("*_ppo_release_log.csv"))
    if len(logs) != 1:
        raise FileNotFoundError(f"Expected one release log in {output_dir}; found {len(logs)}")
    counts: Counter[str] = Counter()
    forced_count = 0
    with logs[0].open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Record_Type") != "STEP":
                continue
            try:
                action = int(float(row.get("Action_Requested", row.get("Action_Executed", ""))))
            except (TypeError, ValueError):
                continue
            counts[ACTION_LABELS.get(action, f"Action{action}")] += 1
            forced_count += str(row.get("Forced_Last_Release", "0")) == "1"
    return counts, forced_count


def run_one(
    hrl_main: Any,
    configs: Any,
    *,
    method_key: str,
    method_label: str,
    seed: int,
    high_level_weight: Path,
    output_root: Path,
    greedy_swap_candidates: int,
    greedy_swap_passes: int,
    plot_reschedules: bool,
) -> dict[str, Any]:
    run_root = output_root / "runs" / method_key / f"seed{seed:03d}"
    run_root.mkdir(parents=True, exist_ok=True)
    configure_run(
        configs,
        method_key=method_key,
        seed=seed,
        high_level_weight=high_level_weight,
        run_root=run_root,
        greedy_swap_candidates=greedy_swap_candidates,
        greedy_swap_passes=greedy_swap_passes,
        plot_reschedules=plot_reschedules,
    )
    final_mk, stats = hrl_main.run_event_driven_until_nevents(
        max_events=int(float(configs.event_horizon)),
        interarrival_mean=float(configs.interarrival_mean),
        burst_K=int(configs.burst_size),
        plot_global_dir=str(run_root),
        write_outputs=True,
        seed_override=int(seed),
        sample_seed_override=int(seed),
    )
    output_dir = Path(str(stats["output_dir"]))
    counts, forced_count = action_counts(output_dir)
    return {
        "Scenario": "baseline",
        "Method": method_label,
        "Method_Key": method_key,
        "Seed": int(seed),
        "Makespan": float(final_mk),
        "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": float(stats["abs_start_time_deviation"]),
        "Pair_Flip_Count": int(stats["pair_flip_count"]),
        "Machine_Change_Count": int(stats["machine_change_count"]),
        "OBJ": float(stats["objective"]),
        "Elapsed_Time_Sec": float(stats["elapsed_time_sec"]),
        "Release_Count": int(stats["release_count"]),
        "HOLD_Count": int(counts["HOLD"]),
        "PPO_Count": int(counts["PPO"]),
        "Greedy_Count": int(counts["Greedy"]),
        "App_Count": int(counts["App"]),
        "Forced_Last_Release_Count": int(forced_count),
        "Output_Dir": str(output_dir),
    }


def read_completed(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            row["Seed"] = int(row["Seed"])
            for field in METRIC_FIELDS:
                row[field] = int(float(row[field])) if field in COUNT_FIELDS else float(row[field])
            rows[(row["Method_Key"], row["Seed"])] = row
    return rows


def write_detail(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["Scenario", "Method", "Method_Key", "Seed", *METRIC_FIELDS,
              "Greedy_Count", "App_Count", "Output_Dir"]
    # Preserve field order while removing repeated count fields.
    fields = list(dict.fromkeys(fields))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, variance ** 0.5


def write_summary(output_root: Path, rows: list[dict[str, Any]], seeds: tuple[int, ...]) -> None:
    table_dir = output_root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / "baseline_comparison.csv"
    fieldnames = ["Method"]
    for field in METRIC_FIELDS:
        label = METRIC_LABELS[field]
        fieldnames.extend([f"{label}_S{seed}" for seed in seeds])
        fieldnames.extend([f"{label}_Mean", f"{label}_Std"])
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for method_key, method_label in METHODS:
            method_rows = {int(row["Seed"]): row for row in rows if row["Method_Key"] == method_key}
            table_row: dict[str, Any] = {"Method": method_label}
            for field in METRIC_FIELDS:
                values = [float(method_rows[seed][field]) for seed in seeds]
                label = METRIC_LABELS[field]
                for seed, value in zip(seeds, values):
                    table_row[f"{label}_S{seed}"] = int(value) if field in COUNT_FIELDS else value
                table_row[f"{label}_Mean"], table_row[f"{label}_Std"] = mean_std(values)
            writer.writerow(table_row)

    md_path = table_dir / "baseline_comparison.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Baseline policy comparison\n\n")
        handle.write(
            "Each metric cell lists seed values in seed order, then population mean +/- standard deviation. "
            "MK=makespan, TD=tardiness, ASD=absolute start-time deviation, "
            "Flip=pair flips, MCh=machine changes, Runtime_s=elapsed seconds, "
            "ForcedLast=forced final release count.\n\n"
        )
        headers = ["Method", *(METRIC_LABELS[field] for field in METRIC_FIELDS)]
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join("---" for _ in headers) + " |\n")
        for method_key, method_label in METHODS:
            method_rows = {int(row["Seed"]): row for row in rows if row["Method_Key"] == method_key}
            cells = [method_label]
            for field in METRIC_FIELDS:
                values = [float(method_rows[seed][field]) for seed in seeds]
                mean, std = mean_std(values)
                digits = 0 if field in COUNT_FIELDS else 2
                seed_values = " / ".join(f"{value:.{digits}f}" for value in values)
                cells.append(f"{seed_values} / {mean:.{digits}f} +/- {std:.{digits}f}")
            handle.write("| " + " | ".join(cells) + " |\n")


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    high_level_weight = resolve_path(args.high_level_weight)
    output_root = resolve_path(args.output_root)
    seeds = tuple(int(seed) for seed in args.seeds)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not high_level_weight.is_file():
        raise FileNotFoundError(high_level_weight)

    output_root.mkdir(parents=True, exist_ok=True)
    detail_path = output_root / "all_seed_results.csv"
    rerun_methods = set(args.rerun_methods)
    completed = read_completed(detail_path) if args.resume or args.recount_only or rerun_methods else {}
    if args.recount_only:
        expected = len(METHODS) * len(seeds)
        if len(completed) != expected:
            raise RuntimeError(f"Expected {expected} completed result rows; found {len(completed)}")
        for row in completed.values():
            counts, forced_count = action_counts(Path(row["Output_Dir"]))
            row.update({
                "HOLD_Count": int(counts["HOLD"]),
                "PPO_Count": int(counts["PPO"]),
                "Greedy_Count": int(counts["Greedy"]),
                "App_Count": int(counts["App"]),
                "Forced_Last_Release_Count": int(forced_count),
            })
        ordered_rows = [completed[(method_key, seed)] for method_key, _ in METHODS for seed in seeds]
        write_detail(detail_path, ordered_rows)
        write_summary(output_root, ordered_rows, seeds)
        print(f"[DETAIL] {detail_path}")
        print(f"[TABLE] {output_root / 'tables' / 'baseline_comparison.csv'}")
        print(f"[TABLE_MD] {output_root / 'tables' / 'baseline_comparison.md'}")
        return
    hrl_main, configs = import_project_modules(config_path, args.device)
    all_rows = list(completed.values())
    total = len(METHODS) * len(seeds)
    current = 0
    for method_key, method_label in METHODS:
        for seed in seeds:
            current += 1
            key = (method_key, seed)
            if key in completed and method_key not in rerun_methods:
                print(f"[SKIP {current}/{total}] {method_label}/seed{seed:02d}", flush=True)
                continue
            print(f"[RUN {current}/{total}] {method_label}/seed{seed:02d}", flush=True)
            row = run_one(
                hrl_main,
                configs,
                method_key=method_key,
                method_label=method_label,
                seed=seed,
                high_level_weight=high_level_weight,
                output_root=output_root,
                greedy_swap_candidates=args.greedy_swap_candidates,
                greedy_swap_passes=args.greedy_swap_passes,
                plot_reschedules=args.plot_reschedules,
            )
            completed[key] = row
            all_rows = list(completed.values())
            write_detail(detail_path, all_rows)
            print(
                f"[DONE] MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                f"OBJ={row['OBJ']:.2f} actions(H/P/G/A)="
                f"{row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}/{row['App_Count']}",
                flush=True,
            )

    if len(completed) != len(METHODS) * len(seeds):
        raise RuntimeError("Result set is incomplete; summary table was not written.")
    ordered_rows = [completed[(method_key, seed)] for method_key, _ in METHODS for seed in seeds]
    write_summary(output_root, ordered_rows, seeds)
    print(f"[DETAIL] {detail_path}")
    print(f"[TABLE] {output_root / 'tables' / 'baseline_comparison.csv'}")
    print(f"[TABLE_MD] {output_root / 'tables' / 'baseline_comparison.md'}")


if __name__ == "__main__":
    main()
