"""Compare a trained HLPPO gate with the slack<0 PPO-reschedule rule.

The default experiment evaluates both high-level policies on baseline, urgent,
and burst_cluster with seeds 1, 2, and 3. Each run uses the three high-level
actions exposed by ``hl_action_mode=lower_methods``:

* HOLD
* PPO reschedule
* greedy insertion

The script writes per-run logs under ``analysis_results`` and creates one
method-row table per scenario.  Each table keeps the three seed values plus
mean and population standard deviation for every KPI and action count.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_mch2_u300_n15_g1_noapp.yml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "analysis_results" / "hlppo005_vs_slack0_3scenarios"
HIGH_LEVEL_WEIGHT = PROJECT_ROOT / "trained_weights" / "high_level" / "HLPPO_mch2_u300_n15_g1_noapp.pth"

SCENARIOS = ("baseline", "urgent", "burst_cluster")
METHODS = (
    ("hlppo_3methods", "HLPPO-PPO-Greedy"),
    ("slack0_ppo", "Slack<0-PPO"),
)
DEFAULT_SEEDS = (1, 2, 3)

ACTION_LABELS = {
    0: "HOLD",
    1: "PPO",
    2: "Greedy",
}
ACTION_FIELDS = ("HOLD_Count", "PPO_Count", "Greedy_Count")
KPI_FIELDS = (
    "Makespan",
    "Tardiness",
    "Abs_Start_Time_Deviation",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "OBJ",
    "Release_Count",
    *ACTION_FIELDS,
    "Forced_Last_Release_Count",
)
DETAIL_FIELDS = ("Scenario", "Method", "Seed", *KPI_FIELDS, "Action_Total", "Output_Dir")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--high-level-weight", type=Path, default=HIGH_LEVEL_WEIGHT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(key for key, _ in METHODS),
        default=[key for key, _ in METHODS],
    )
    parser.add_argument("--device", default="", help="Optional device override, e.g. cpu or cuda")
    parser.add_argument("--greedy-swap-candidates", type=int, default=None)
    parser.add_argument("--greedy-swap-passes", type=int, default=None)
    parser.add_argument(
        "--plot-reschedules",
        action="store_true",
        help="Force HRL per-release Gantt/details output (slower; default follows YAML fast_mode)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed scenario/method/seed rows already in all_seed_results.csv",
    )
    return parser.parse_args()


def import_project_modules(config_path: Path, device: str):
    # params.py parses command-line arguments during import.
    sys.argv = [sys.argv[0], "--config", str(config_path.resolve())]
    if device:
        sys.argv.extend(["--device", device])
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import hrl_main  # noqa: WPS433, E402
    from params import configs  # noqa: E402

    return hrl_main, configs


def configure_run(
    configs: Any,
    *,
    scenario: str,
    method_key: str,
    seed: int,
    output_root: Path,
    high_level_weight: Path,
    greedy_swap_candidates: int | None = None,
    greedy_swap_passes: int | None = None,
    plot_reschedules: bool = False,
) -> Path:
    run_root = output_root / "runs" / scenario / method_key
    run_root.mkdir(parents=True, exist_ok=True)

    configs.hl_env_scenario = scenario
    configs.hl_env_scenario_resolved = ""
    configs.event_seed = int(seed)
    configs.eval_seed = int(seed)
    configs.hl_action_mode = "lower_methods"
    configs.scheduler_type = "PPO"
    configs.hl_ppo_model_path = str(high_level_weight)
    # Keep the nested Windows release-log paths below the legacy MAX_PATH limit.
    configs.hl_ppo_name = "eval"
    configs.hl_eval_action_selection = "greedy"
    configs.ll_eval_action_selection = "greedy"
    configs.ll_rollout_k = 1
    # Match HRL_MAIN: honor the config's fast_mode unless full per-release plots
    # are explicitly requested for this run.
    if plot_reschedules:
        configs.fast_mode = False
    if greedy_swap_candidates is not None:
        configs.greedy_swap_candidates = int(greedy_swap_candidates)
    if greedy_swap_passes is not None:
        configs.greedy_swap_passes = int(greedy_swap_passes)
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.main_sample_runs = 1
    configs.eval_runs_per_instance = 1
    configs.plot_global_dir = str(run_root)
    configs.plot_run_name = f"{scenario}_{method_key}_seed{int(seed):03d}"

    if method_key == "hlppo_3methods":
        configs.hl_gate_policy = "ppo"
    elif method_key == "slack0_ppo":
        configs.hl_gate_policy = "slack_threshold"
        configs.hl_buffer_slack_release_threshold = 0.0
    else:
        raise ValueError(f"Unknown method: {method_key}")

    return run_root


def read_action_counts(output_dir: Path) -> tuple[Counter[str], int]:
    logs = sorted(output_dir.glob("*_ppo_release_log.csv"))
    if len(logs) != 1:
        raise FileNotFoundError(
            f"Expected one full release log in {output_dir}, found {len(logs)}"
        )

    counts: Counter[str] = Counter()
    forced_last_release_count = 0
    with logs[0].open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("Record_Type") != "STEP":
                continue
            try:
                action = int(row.get("Action_Executed", ""))
            except (TypeError, ValueError):
                continue
            counts[ACTION_LABELS.get(action, f"Action{action}")] += 1
            if str(row.get("Forced_Last_Release", "0")) == "1":
                forced_last_release_count += 1
    return counts, forced_last_release_count


def run_one(
    hrl_main: Any,
    configs: Any,
    *,
    scenario: str,
    method_key: str,
    method_label: str,
    seed: int,
    output_root: Path,
    high_level_weight: Path,
    greedy_swap_candidates: int | None = None,
    greedy_swap_passes: int | None = None,
    plot_reschedules: bool = False,
) -> dict[str, Any]:
    run_root = configure_run(
        configs,
        scenario=scenario,
        method_key=method_key,
        seed=seed,
        output_root=output_root,
        high_level_weight=high_level_weight,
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
    action_counts, forced_count = read_action_counts(output_dir)
    row: dict[str, Any] = {
        "Scenario": scenario,
        "Method": method_label,
        "Seed": int(seed),
        "Makespan": float(final_mk),
        "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": float(stats["abs_start_time_deviation"]),
        "Pair_Flip_Count": int(stats["pair_flip_count"]),
        "Machine_Change_Count": int(stats["machine_change_count"]),
        "OBJ": float(stats["objective"]),
        "Release_Count": int(stats["release_count"]),
        "HOLD_Count": int(action_counts["HOLD"]),
        "PPO_Count": int(action_counts["PPO"]),
        "Greedy_Count": int(action_counts["Greedy"]),
        "Forced_Last_Release_Count": int(forced_count),
        "Action_Total": int(sum(action_counts.values())),
        "Output_Dir": str(output_dir),
    }
    return row


def write_detail_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_detail_csv(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    loaded: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            row["Seed"] = int(row["Seed"])
            for field in KPI_FIELDS + ("Action_Total",):
                if field.endswith("_Count") or field in {"Release_Count", "Action_Total"}:
                    row[field] = int(float(row[field]))
                else:
                    row[field] = float(row[field])
            key = (str(row["Scenario"]), str(row["Method"]), int(row["Seed"]))
            loaded[key] = row
    return loaded


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, variance ** 0.5


def format_value(value: float, *, count: bool = False) -> str:
    if count:
        return f"{value:.0f}"
    return f"{value:.3f}"


def scenario_table_rows(
    detail: dict[tuple[str, str, int], dict[str, Any]],
    *,
    scenario: str,
    seeds: tuple[int, ...],
    methods: tuple[tuple[str, str], ...] = METHODS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method_key, method_label in methods:
        seed_rows = [
            detail[(scenario, method_label, seed)]
            for seed in seeds
        ]
        table_row: dict[str, Any] = {"Method": method_label}
        for field in KPI_FIELDS:
            is_count = field.endswith("_Count") or field == "Release_Count"
            values = [float(seed_row[field]) for seed_row in seed_rows]
            for seed, value in zip(seeds, values):
                table_row[f"{field}_Seed{seed}"] = int(value) if is_count else value
            mean, std = mean_std(values)
            table_row[f"{field}_Mean"] = mean
            table_row[f"{field}_Std"] = std
        rows.append(table_row)
    return rows


def write_scenario_table(
    output_root: Path,
    *,
    scenario: str,
    table_rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
) -> tuple[Path, Path]:
    table_dir = output_root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / f"{scenario}_table.csv"
    fieldnames = ["Method"]
    for field in KPI_FIELDS:
        fieldnames.extend([f"{field}_Seed{seed}" for seed in seeds])
        fieldnames.extend([f"{field}_Mean", f"{field}_Std"])
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    md_path = table_dir / f"{scenario}_table.md"
    md_headers = ["Method", *KPI_FIELDS]
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {scenario} comparison\n\n")
        handle.write("Each cell is `seed1 / seed2 / seed3 / mean +/- std`.\n\n")
        handle.write("| " + " | ".join(md_headers) + " |\n")
        handle.write("| " + " | ".join("---" for _ in md_headers) + " |\n")
        for row in table_rows:
            cells = [str(row["Method"])]
            for field in KPI_FIELDS:
                is_count = field.endswith("_Count") or field == "Release_Count"
                seed_values = [
                    format_value(float(row[f"{field}_Seed{seed}"]), count=is_count)
                    for seed in seeds
                ]
                mean = format_value(float(row[f"{field}_Mean"]), count=False)
                std = format_value(float(row[f"{field}_Std"]), count=False)
                cells.append(" / ".join(seed_values) + f" / {mean} +/- {std}")
            handle.write("| " + " | ".join(cells) + " |\n")
    return csv_path, md_path


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    high_level_weight = args.high_level_weight.resolve()
    output_root = args.output_root.resolve()
    scenarios = tuple(args.scenarios)
    seeds = tuple(int(seed) for seed in args.seeds)
    requested_methods = set(args.methods)
    methods = tuple((key, label) for key, label in METHODS if key in requested_methods)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not high_level_weight.is_file():
        raise FileNotFoundError(high_level_weight)

    output_root.mkdir(parents=True, exist_ok=True)
    detail_path = output_root / "all_seed_results.csv"
    detail = load_detail_csv(detail_path) if args.resume else {}
    hrl_main, configs = import_project_modules(config_path, args.device)
    effective_fast_mode = bool(getattr(configs, "fast_mode", True)) and not args.plot_reschedules
    swap_candidates = (
        args.greedy_swap_candidates
        if args.greedy_swap_candidates is not None
        else getattr(configs, "greedy_swap_candidates", 0)
    )
    swap_passes = (
        args.greedy_swap_passes
        if args.greedy_swap_passes is not None
        else getattr(configs, "greedy_swap_passes", 0)
    )
    swap_source = (
        "CLI override"
        if args.greedy_swap_candidates is not None or args.greedy_swap_passes is not None
        else "YAML"
    )
    print(
        f"[MODE] HRL_MAIN event loop; fast_mode={effective_fast_mode}; "
        f"per-release plots={'enabled' if not effective_fast_mode else 'disabled'}; "
        f"greedy swap={swap_candidates}/{swap_passes} ({swap_source})",
        flush=True,
    )

    total = len(scenarios) * len(methods) * len(seeds)
    completed = 0
    for scenario in scenarios:
        for method_key, method_label in methods:
            for seed in seeds:
                completed += 1
                key = (scenario, method_label, seed)
                if key in detail:
                    print(f"[SKIP {completed}/{total}] {scenario}/{method_label}/seed{seed:02d}", flush=True)
                    continue
                print(f"[RUN {completed}/{total}] {scenario}/{method_label}/seed{seed:02d}", flush=True)
                row = run_one(
                    hrl_main,
                    configs,
                    scenario=scenario,
                    method_key=method_key,
                    method_label=method_label,
                    seed=seed,
                    output_root=output_root,
                    high_level_weight=high_level_weight,
                    greedy_swap_candidates=args.greedy_swap_candidates,
                    greedy_swap_passes=args.greedy_swap_passes,
                    plot_reschedules=args.plot_reschedules,
                )
                detail[key] = row
                write_detail_csv(detail_path, detail.values())
                print(
                    f"[DONE] MK={row['Makespan']:.3f} TD={row['Tardiness']:.3f} "
                    f"OBJ={row['OBJ']:.3f} actions="
                    f"{row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}",
                    flush=True,
                )

    table_paths = []
    for scenario in scenarios:
        table_rows = scenario_table_rows(
            detail, scenario=scenario, seeds=seeds, methods=methods
        )
        table_paths.append(write_scenario_table(output_root, scenario=scenario, table_rows=table_rows, seeds=seeds))

    print(f"[DETAIL] {detail_path}")
    for csv_path, md_path in table_paths:
        print(f"[TABLE] {csv_path}")
        print(f"[TABLE_MD] {md_path}")


if __name__ == "__main__":
    main()
