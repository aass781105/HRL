"""Run lower-level PPO at every arrival and export tail-slack trajectories.

The three scenarios are evaluated with the same lower-level checkpoint and
three event seeds per scenario. The high-level gate is forced to action 1,
which means PPO reschedule, at every arrival event.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
from collections import Counter
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "yaml_config" / "HLPPO.yml"
DEFAULT_MODEL = ROOT / "trained_weights" / "lower_level" / "referencePPO.pth"
DEFAULT_OUTPUT_ROOT = ROOT / "analysis_results" / "always_ppo_tail_slack_3scenarios"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="", help="Optional device override, e.g. cpu or cuda")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def import_project_modules(config_path: Path, device: str):
    # params.py parses sys.argv during import, so configure it before imports.
    sys.argv = [sys.argv[0], "--config", str(config_path.resolve())]
    if device:
        sys.argv.extend(["--device", device])
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import hrl_main  # noqa: WPS433,E402
    from params import configs  # noqa: WPS433,E402

    return hrl_main, configs


def configure_run(
    configs: Any,
    *,
    scenario: str,
    seed: int,
    model_path: Path,
    run_root: Path,
) -> None:
    configs.hl_env_scenario = scenario
    configs.hl_env_scenario_resolved = ""
    configs.event_seed = int(seed)
    configs.eval_seed = int(seed)
    configs.hl_action_mode = "lower_methods"
    configs.hl_gate_policy = "always_ppo"
    configs.hl_gate_decision_interval = 1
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
    configs.plot_run_name = f"always_ppo_{scenario}_seed{int(seed):03d}"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_one(output_dir: Path, pattern: str) -> Path:
    candidates = sorted(output_dir.glob(pattern))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one {pattern!r} in {output_dir}, found {len(candidates)}"
        )
    return candidates[0]


def as_float(row: dict[str, str], field: str, default: float = 0.0) -> float:
    value = row.get(field, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def as_int(row: dict[str, str], field: str, default: int = 0) -> int:
    value = row.get(field, "")
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def read_arrival_rows(
    output_dir: Path,
    *,
    scenario: str,
    seed: int,
) -> tuple[list[dict[str, object]], Counter[str]]:
    release_path = find_one(output_dir, "*_ppo_release_log.csv")
    raw_path = find_one(output_dir, "*_raw_state.csv")
    release_rows = [
        row
        for row in read_csv_rows(release_path)
        if row.get("Record_Type") == "STEP"
    ]
    raw_rows = [
        row
        for row in read_csv_rows(raw_path)
        if row.get("Event_ID", "").strip().isdigit()
    ]
    raw_by_event = {as_int(row, "Event_ID"): row for row in raw_rows}

    action_counts: Counter[str] = Counter()
    arrival_rows: list[dict[str, object]] = []
    for release in release_rows:
        event_id = as_int(release, "Event_ID")
        raw = raw_by_event.get(event_id, {})
        action = as_int(release, "Action_Executed", as_int(raw, "Action"))
        action_str = release.get("Action_Str", "") or raw.get("Action_Str", "")
        action_counts[action_str] += 1

        # Raw state contains the complete tail-slack distribution. The release
        # log supplies the action, TD, stability, and objective at the same event.
        arrival_rows.append(
            {
                "Scenario": scenario,
                "Seed": int(seed),
                "Event_ID": event_id,
                "Time": release.get("Time", ""),
                "Action_Executed": action,
                "Action_Str": action_str,
                "Lower_Method": release.get("Lower_Method", ""),
                "Buffer_Jobs_Before": as_int(release, "Buffer_Jobs_Before"),
                "Buffer_Jobs_After": as_int(release, "Buffer_Jobs_After"),
                "Buffer_Min_Slack": as_float(release, "Buffer_Min_Slack"),
                "Tail_Slack_Neg_Ratio": as_float(raw, "Raw_Buffer_WIP_Tail_NegSlack_Ratio"),
                "Tail_Slack_Min": as_float(raw, "Raw_Buffer_WIP_Tail_Min_Slack", as_float(release, "Buffer_WIP_Tail_Min_Slack")),
                "Tail_Slack_Avg": as_float(raw, "Raw_Buffer_WIP_Tail_Avg_Slack"),
                "Tail_Slack_Max": as_float(raw, "Raw_Buffer_WIP_Tail_Max_Slack"),
                "Tail_Slack_Std": as_float(raw, "Raw_Buffer_WIP_Tail_Slack_Std"),
                "Tail_Slack_Q25": as_float(raw, "Raw_Buffer_WIP_Tail_Slack_Q25"),
                "Tail_Slack_Neg_Sum": as_float(raw, "Raw_Buffer_WIP_Tail_NegSlack_Sum"),
                "WIP_Avg_Machine_Last_Completion": as_float(raw, "Raw_WIP_Avg_Machine_Last_Completion"),
                "WIP_Avg_Machine_Tail_Gap": as_float(raw, "Raw_WIP_Avg_Machine_Tail_Gap"),
                "WIP_Job_Count": as_int(release, "WIP_Job_Count"),
                "WIP_OP_Count": as_int(release, "WIP_OP_Count"),
                "TD_Before": as_float(release, "TD_Before"),
                "TD_After": as_float(release, "TD_After"),
                "OBJ": as_float(release, "OBJ"),
                "ASD": as_float(release, "ASD"),
                "Flip": as_int(release, "Flip"),
                "Machine_Change": as_int(release, "Machine_Change"),
                "ASD_Total": as_float(release, "ASD_Total"),
                "Flip_Total": as_int(release, "Flip_Total"),
                "Machine_Change_Total": as_int(release, "Machine_Change_Total"),
                "Makespan": as_float(release, "Makespan"),
                "Total_Tardiness": as_float(release, "Total_Tardiness"),
            }
        )
    return arrival_rows, action_counts


def summarize_run(
    *,
    scenario: str,
    seed: int,
    stats: dict[str, object],
    arrival_rows: list[dict[str, object]],
    action_counts: Counter[str],
    output_dir: Path,
) -> dict[str, object]:
    tail_min_values = [
        float(row["Tail_Slack_Min"])
        for row in arrival_rows
        if row.get("Tail_Slack_Min") is not None
    ]
    tail_avg_values = [
        float(row["Tail_Slack_Avg"])
        for row in arrival_rows
        if row.get("Tail_Slack_Avg") is not None
    ]
    tail_max_values = [
        float(row["Tail_Slack_Max"])
        for row in arrival_rows
        if row.get("Tail_Slack_Max") is not None
    ]
    negative_arrivals = sum(value < 0.0 for value in tail_min_values)
    ppo_mismatch = sum(
        int(row["Action_Executed"]) != 1 for row in arrival_rows
    )
    return {
        "Scenario": scenario,
        "Seed": int(seed),
        "Arrivals": len(arrival_rows),
        "PPO_Arrivals": action_counts.get("ppo_reschedule", 0),
        "Non_PPO_Arrivals": ppo_mismatch,
        "HOLD_Count": action_counts.get("HOLD", 0),
        "PPO_Count": action_counts.get("ppo_reschedule", 0),
        "Greedy_Count": action_counts.get("greedy_insertion", 0),
        "App_Count": action_counts.get("ppo_append", 0),
        "Makespan": float(stats["makespan"]),
        "Tardiness": float(stats["total_tardiness"]),
        "Abs_Start_Time_Deviation": float(stats["abs_start_time_deviation"]),
        "Pair_Flip_Count": int(stats["pair_flip_count"]),
        "Machine_Change_Count": int(stats["machine_change_count"]),
        "OBJ": float(stats["objective"]),
        "Release_Count": int(stats["release_count"]),
        "Tail_Slack_Avg_Over_Arrivals": (
            sum(tail_avg_values) / len(tail_avg_values) if tail_avg_values else 0.0
        ),
        "Tail_Slack_Avg_Max_Over_Arrivals": (
            sum(tail_max_values) / len(tail_max_values) if tail_max_values else 0.0
        ),
        "Tail_Slack_Worst_Min_Over_Arrivals": (
            min(tail_min_values) if tail_min_values else 0.0
        ),
        "Tail_Slack_Negative_Arrival_Count": negative_arrivals,
        "Tail_Slack_Negative_Arrival_Ratio": (
            negative_arrivals / len(tail_min_values) if tail_min_values else 0.0
        ),
        "Output_Dir": str(output_dir),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    model_path = resolve_path(args.model_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Lower-level PPO checkpoint not found: {model_path}")

    if args.output_root is None:
        output_root = DEFAULT_OUTPUT_ROOT
        if output_root.exists() and any(output_root.iterdir()):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_root = output_root.with_name(f"{output_root.name}_{stamp}")
    else:
        output_root = resolve_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    arrival_dir = output_root / "arrival_logs"
    arrival_dir.mkdir(parents=True, exist_ok=True)

    hrl_main, configs = import_project_modules(config_path, args.device)
    all_arrival_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    cases = [(scenario, seed) for scenario in args.scenarios for seed in args.seeds]

    for index, (scenario, seed) in enumerate(cases, start=1):
        run_root = output_root / "runs" / scenario / f"seed{seed:03d}"
        run_root.mkdir(parents=True, exist_ok=True)
        configure_run(
            configs,
            scenario=scenario,
            seed=seed,
            model_path=model_path,
            run_root=run_root,
        )
        print(f"[{index:02d}/{len(cases)}] START scenario={scenario} seed={seed}")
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
        arrival_rows, action_counts = read_arrival_rows(
            output_dir, scenario=scenario, seed=seed
        )
        # hrl_main returns MK through the positional result; keep it in the
        # summary without changing its public stats dictionary.
        stats = dict(stats)
        stats["makespan"] = float(final_mk)
        summary = summarize_run(
            scenario=scenario,
            seed=seed,
            stats=stats,
            arrival_rows=arrival_rows,
            action_counts=action_counts,
            output_dir=output_dir,
        )
        case_path = arrival_dir / f"tail_slack_{scenario}_seed{seed:03d}.csv"
        write_csv(case_path, arrival_rows)
        all_arrival_rows.extend(arrival_rows)
        summaries.append(summary)
        print(
            f"[{index:02d}/{len(cases)}] DONE scenario={scenario} seed={seed} "
            f"arrivals={len(arrival_rows)} PPO={action_counts.get('ppo_reschedule', 0)} "
            f"MK={float(final_mk):.3f} TD={float(stats['total_tardiness']):.3f} "
            f"OBJ={float(stats['objective']):.3f} "
            f"TailAvg={float(summary['Tail_Slack_Avg_Over_Arrivals']):.3f} "
            f"TailMaxAvg={float(summary['Tail_Slack_Avg_Max_Over_Arrivals']):.3f}"
        )

    all_path = output_root / "all_arrival_tail_slack.csv"
    summary_path = output_root / "summary.csv"
    write_csv(all_path, all_arrival_rows)
    write_csv(summary_path, summaries)
    print(f"[SUMMARY] {summary_path}")
    print(f"[ARRIVALS] {all_path} rows={len(all_arrival_rows)}")
    print(f"[SUMMARY] cases={len(summaries)}")


if __name__ == "__main__":
    main()
