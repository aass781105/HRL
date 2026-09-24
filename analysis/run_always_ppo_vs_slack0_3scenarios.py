"""Compare always-PPO with the ordinary-slack<0 PPO rule.

Both policies use the same lower-level referencePPO scheduler, the same
dynamic instance generator, and the same three concrete environment presets.
The gate is evaluated at every arrival event:

* ``always_ppo``: execute lower-level PPO at every arrival;
* ``slack0_ppo``: execute PPO only when ordinary buffer minimum slack is < 0,
  otherwise HOLD.

The runner writes one detailed row per scenario/seed/method and one table per
scenario with seed values plus population mean and standard deviation.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_3scenarios_fixed100.yml"
DEFAULT_MODEL = PROJECT_ROOT / "trained_weights" / "lower_level" / "referencePPO.pth"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "analysis_results" / "always_ppo_vs_slack0_3scenarios_urgent10"

SCENARIOS = ("baseline", "urgent", "burst_cluster")
METHODS = (
    ("always_ppo", "Always-PPO"),
    ("slack0_ppo", "Slack<0-PPO"),
)
DEFAULT_SEEDS = tuple(range(1, 11))

ACTION_LABELS = {
    0: "HOLD",
    1: "PPO",
    2: "Greedy",
    3: "App",
}
COUNT_FIELDS = (
    "Release_Count",
    "HOLD_Count",
    "PPO_Count",
    "Greedy_Count",
    "App_Count",
    "Forced_Last_Release_Count",
    "Action_Total",
)
KPI_FIELDS = (
    "Makespan",
    "Tardiness",
    "Abs_Start_Time_Deviation",
    "Pair_Flip_Count",
    "Machine_Change_Count",
    "OBJ",
    "Elapsed_Time_Sec",
    *COUNT_FIELDS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="", help="Optional device override, e.g. cpu or cuda")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of independent case processes; 1 keeps sequential execution.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed rows already present in all_seed_results.csv",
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


def configure_run(
    configs: Any,
    *,
    scenario: str,
    method_key: str,
    seed: int,
    model_path: Path,
    output_root: Path,
) -> Path:
    run_root = output_root / "runs" / scenario / method_key
    run_root.mkdir(parents=True, exist_ok=True)

    configs.hl_env_scenario = scenario
    configs.hl_env_scenario_resolved = ""
    configs.event_seed = int(seed)
    configs.eval_seed = int(seed)
    configs.hl_action_mode = "lower_methods"
    gate_policy = {
        "always_ppo": "always_ppo",
        "slack0_ppo": "slack_threshold",
    }[method_key]
    configs.hl_gate_policy = gate_policy
    configs.hl_gate_decision_interval = 1
    configs.hl_buffer_slack_release_threshold = 0.0
    configs.scheduler_type = "PPO"
    configs.ll_ppo_model_path = str(model_path)
    configs.ll_eval_action_selection = "greedy"
    configs.ll_rollout_k = 1
    configs.fast_mode = True
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.main_sample_runs = 1
    configs.eval_runs_per_instance = 1
    configs.plot_global_dir = str(run_root)
    configs.plot_run_name = f"{scenario}_{method_key}_seed{int(seed):03d}"
    return run_root


def find_one(output_dir: Path, pattern: str) -> Path:
    candidates = sorted(output_dir.glob(pattern))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one {pattern!r} in {output_dir}, found {len(candidates)}"
        )
    return candidates[0]


def read_action_counts(output_dir: Path) -> tuple[Counter[str], int]:
    log_path = find_one(output_dir, "*_ppo_release_log.csv")
    with log_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    step_rows = [row for row in rows if row.get("Record_Type") == "STEP"]
    if not step_rows:
        step_rows = [row for row in rows if row.get("Record_Type") == "EVENT"]

    counts: Counter[str] = Counter()
    forced_last_release_count = 0
    for row in step_rows:
        try:
            action = int(float(row.get("Action_Executed", "")))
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
    model_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    run_root = configure_run(
        configs,
        scenario=scenario,
        method_key=method_key,
        seed=seed,
        model_path=model_path,
        output_root=output_root,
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
    action_total = int(sum(action_counts.values()))
    return {
        "Scenario": scenario,
        "Method": method_label,
        "Seed": int(seed),
        "Makespan": float(final_mk),
        "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": float(stats["abs_start_time_deviation"]),
        "Pair_Flip_Count": int(stats["pair_flip_count"]),
        "Machine_Change_Count": int(stats["machine_change_count"]),
        "OBJ": float(stats["objective"]),
        "Elapsed_Time_Sec": float(stats["elapsed_time_sec"]),
        "Release_Count": int(stats["release_count"]),
        "HOLD_Count": int(action_counts["HOLD"]),
        "PPO_Count": int(action_counts["PPO"]),
        "Greedy_Count": int(action_counts["Greedy"]),
        "App_Count": int(action_counts["App"]),
        "Forced_Last_Release_Count": int(forced_count),
        "Action_Total": action_total,
        "Output_Dir": str(output_dir),
    }


def run_case_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one isolated case in a fresh project/config process."""
    hrl_main, configs = import_project_modules(
        Path(payload["config_path"]),
        str(payload["device"]),
    )
    return run_one(
        hrl_main,
        configs,
        scenario=str(payload["scenario"]),
        method_key=str(payload["method_key"]),
        method_label=str(payload["method_label"]),
        seed=int(payload["seed"]),
        model_path=Path(payload["model_path"]),
        output_root=Path(payload["output_root"]),
    )


def write_detail_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    fields = ["Scenario", "Method", "Seed", *KPI_FIELDS, "Output_Dir"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_detail_csv(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    loaded: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            row["Seed"] = int(row["Seed"])
            for field in KPI_FIELDS:
                if field in COUNT_FIELDS:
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


def scenario_table_rows(
    detail: dict[tuple[str, str, int], dict[str, Any]],
    *,
    scenario: str,
    seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, method_label in METHODS:
        seed_rows = [detail[(scenario, method_label, seed)] for seed in seeds]
        table_row: dict[str, Any] = {"Method": method_label}
        for field in KPI_FIELDS:
            values = [float(row[field]) for row in seed_rows]
            for seed, value in zip(seeds, values):
                table_row[f"{field}_Seed{seed}"] = int(value) if field in COUNT_FIELDS else value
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
) -> None:
    table_dir = output_root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / f"{scenario}_table.csv"
    fields = ["Method"]
    for field in KPI_FIELDS:
        fields.extend([f"{field}_Seed{seed}" for seed in seeds])
        fields.extend([f"{field}_Mean", f"{field}_Std"])
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)

    md_path = table_dir / f"{scenario}_table.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {scenario} comparison\n\n")
        handle.write("Each cell is `seed1 ... seed10 / mean +/- population std`.\n\n")
        headers = ["Method", *KPI_FIELDS]
        handle.write("| " + " | ".join(headers) + " |\n")
        handle.write("| " + " | ".join("---" for _ in headers) + " |\n")
        for row in table_rows:
            cells = [str(row["Method"])]
            for field in KPI_FIELDS:
                seed_values = [
                    f"{float(row[f'{field}_Seed{seed}']):.0f}"
                    if field in COUNT_FIELDS
                    else f"{float(row[f'{field}_Seed{seed}']):.3f}"
                    for seed in seeds
                ]
                cells.append(
                    " / ".join(seed_values)
                    + f" / {float(row[f'{field}_Mean']):.3f} +/- {float(row[f'{field}_Std']):.3f}"
                )
            handle.write("| " + " | ".join(cells) + " |\n")


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    model_path = resolve_path(args.model_path)
    output_root = resolve_path(args.output_root)
    scenarios = tuple(args.scenarios)
    seeds = tuple(int(seed) for seed in args.seeds)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    output_root.mkdir(parents=True, exist_ok=True)
    detail_path = output_root / "all_seed_results.csv"
    detail = load_detail_csv(detail_path) if args.resume else {}
    total = len(scenarios) * len(METHODS) * len(seeds)
    completed = 0
    pending: list[dict[str, Any]] = []
    for scenario in scenarios:
        for method_key, method_label in METHODS:
            for seed in seeds:
                completed += 1
                key = (scenario, method_label, seed)
                if key in detail:
                    print(f"[SKIP {completed}/{total}] {scenario}/{method_key}/seed{seed:02d}", flush=True)
                    continue
                pending.append(
                    {
                        "config_path": str(config_path),
                        "model_path": str(model_path),
                        "output_root": str(output_root),
                        "scenario": scenario,
                        "method_key": method_key,
                        "method_label": method_label,
                        "seed": int(seed),
                        "device": args.device,
                    }
                )

    def record_done(row: dict[str, Any]) -> None:
        key = (str(row["Scenario"]), str(row["Method"]), int(row["Seed"]))
        detail[key] = row
        write_detail_csv(detail_path, detail.values())
        print(
            f"[DONE] {row['Scenario']}/{row['Method']}/seed{int(row['Seed']):02d} "
            f"MK={row['Makespan']:.3f} TD={row['Tardiness']:.3f} "
            f"OBJ={row['OBJ']:.3f} actions="
            f"{row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}/{row['App_Count']}",
            flush=True,
        )

    if int(args.workers) <= 1:
        hrl_main, configs = import_project_modules(config_path, args.device)
        for payload in pending:
            print(
                f"[RUN] {payload['scenario']}/{payload['method_key']}/seed{int(payload['seed']):02d}",
                flush=True,
            )
            record_done(
                run_one(
                    hrl_main,
                    configs,
                    scenario=str(payload["scenario"]),
                    method_key=str(payload["method_key"]),
                    method_label=str(payload["method_label"]),
                    seed=int(payload["seed"]),
                    model_path=model_path,
                    output_root=output_root,
                )
            )
    else:
        print(f"[PARALLEL] workers={int(args.workers)} pending={len(pending)}", flush=True)
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {
                executor.submit(run_case_worker, payload): payload
                for payload in pending
            }
            for future in as_completed(futures):
                payload = futures[future]
                try:
                    record_done(future.result())
                except Exception as exc:
                    print(
                        f"[FAILED] {payload['scenario']}/{payload['method_key']}/seed{int(payload['seed']):02d}: {exc}",
                        flush=True,
                    )
                    raise

    for scenario in scenarios:
        rows = scenario_table_rows(detail, scenario=scenario, seeds=seeds)
        write_scenario_table(output_root, scenario=scenario, table_rows=rows, seeds=seeds)

    print(f"[DETAIL] {detail_path}")
    for scenario in scenarios:
        print(f"[TABLE] {output_root / 'tables' / f'{scenario}_table.csv'}")
        print(f"[TABLE_MD] {output_root / 'tables' / f'{scenario}_table.md'}")


if __name__ == "__main__":
    main()
