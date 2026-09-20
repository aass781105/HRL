"""Benchmark greedy insertion variants on the fixed dynamic smoke stream.

All variants use the same baseline scenario, arrival seed, PPO lower-level
checkpoint, ordinary ``slack < 0`` gate, and five-job release cap. The output
summary reports greedy solve time and tardiness so search quality can be
compared without mixing in high-level PPO exploration.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_3scenarios_fixed100.yml"
VARIANTS = (
    "baseline",
    "sequential",
    "td_delta",
    "repair",
    "beam3",
    "lookahead",
    "adaptive",
    "risk_order",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path,
                        default=PROJECT_ROOT / "analysis_results" / "greedy_variants")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=list(VARIANTS))
    parser.add_argument("--repair-passes", type=int, default=2)
    parser.add_argument("--repair-max-candidates", type=int, default=None)
    return parser.parse_args()


def import_project_modules(config_path: Path):
    sys.argv = [sys.argv[0], "--config", str(config_path.resolve())]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import hrl_main  # noqa: WPS433, E402
    from params import configs  # noqa: E402
    return hrl_main, configs


def configure_variant(
    configs,
    variant: str,
    seed: int,
    output_dir: Path,
    repair_passes: int,
    repair_max_candidates: int | None,
) -> None:
    configs.hl_env_scenario = "baseline"
    configs.hl_env_scenario_resolved = "baseline"
    configs.event_seed = int(seed)
    configs.hl_action_mode = "lower_methods"
    configs.hl_gate_policy = "slack_greedy_only"
    configs.scheduler_type = "PPO"
    configs.ll_eval_action_selection = "greedy"
    configs.greedy_variant = variant
    configs.greedy_repair_passes = int(repair_passes)
    configs.greedy_repair_max_candidates = repair_max_candidates
    # Keep the gate and the release selector on the same ordinary-slack scope.
    configs.greedy_selection_reference = "ordinary"
    configs.fast_mode = True
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.plot_global_dir = str(output_dir)
    configs.plot_run_name = f"greedy_{variant}"


def find_release_log(output_dir: Path) -> Path:
    logs = sorted(output_dir.rglob("*_ppo_release_log.csv"))
    if not logs:
        raise FileNotFoundError(f"No release log under {output_dir}")
    return logs[-1]


def summarize_log(path: Path) -> dict[str, float | int]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    greedy_rows = [
        row for row in rows
        if row.get("Record_Type") == "STEP"
        and row.get("Action_Str") == "greedy_insertion"
        and int(float(row.get("Released", 0) or 0)) > 0
    ]
    solve_times = [float(row["Solve_Time_Sec"]) for row in greedy_rows]
    td_after = [float(row["TD_After"]) for row in greedy_rows]
    return {
        "greedy_release_count": len(greedy_rows),
        "avg_greedy_solve_time_sec": (
            sum(solve_times) / len(solve_times) if solve_times else 0.0
        ),
        "total_greedy_solve_time_sec": sum(solve_times),
        "max_greedy_solve_time_sec": max(solve_times, default=0.0),
        "avg_td_after_greedy_release": (
            sum(td_after) / len(td_after) if td_after else 0.0
        ),
        "last_td_after_greedy_release": td_after[-1] if td_after else 0.0,
    }


def run_variant(
    hrl_main,
    configs,
    variant: str,
    seed: int,
    output_root: Path,
    repair_passes: int,
    repair_max_candidates: int | None,
) -> dict:
    output_dir = output_root / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_variant(
        configs,
        variant,
        seed,
        output_dir,
        repair_passes,
        repair_max_candidates,
    )
    final_mk, stats = hrl_main.run_event_driven_until_nevents(
        max_events=int(configs.event_horizon),
        interarrival_mean=float(configs.interarrival_mean),
        burst_K=int(configs.burst_size),
        plot_global_dir=str(output_dir),
        write_outputs=True,
        seed_override=int(seed),
        sample_seed_override=int(seed),
    )
    output_dir = Path(stats["output_dir"] or output_dir)
    release_log = find_release_log(output_dir)
    row = {
        "variant": variant,
        "seed": int(seed),
        "scenario": "baseline",
        "makespan": float(final_mk),
        "total_tardiness": float(stats["total_tardiness"]),
        "objective": float(stats["objective"]),
        "release_count": int(stats["release_count"]),
        "elapsed_time_sec": float(stats["elapsed_time_sec"]),
        "release_log": str(release_log),
    }
    row.update(summarize_log(release_log))
    return row


def write_summary(output_root: Path, rows: list[dict]) -> Path:
    fields = [
        "variant", "seed", "scenario", "makespan", "total_tardiness",
        "objective", "release_count", "greedy_release_count",
        "avg_greedy_solve_time_sec", "total_greedy_solve_time_sec",
        "max_greedy_solve_time_sec", "avg_td_after_greedy_release",
        "last_td_after_greedy_release", "elapsed_time_sec", "release_log",
    ]
    path = output_root / "greedy_variant_summary.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    output_root = args.output_root.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    output_root.mkdir(parents=True, exist_ok=True)
    hrl_main, configs = import_project_modules(config_path)
    print(f"[OUTPUT] {output_root}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[ENV] scenario=baseline seed={int(args.seed)}", flush=True)
    rows = []
    for variant in args.variants:
        print(f"[RUN] {variant}", flush=True)
        row = run_variant(
            hrl_main,
            configs,
            variant,
            int(args.seed),
            output_root,
            int(args.repair_passes),
            args.repair_max_candidates,
        )
        rows.append(row)
        print(
            f"[DONE] {variant} TD={row['total_tardiness']:.3f} "
            f"avg_solve={row['avg_greedy_solve_time_sec']:.4f}s "
            f"greedy_releases={row['greedy_release_count']}",
            flush=True,
        )
    summary = write_summary(output_root, rows)
    print(f"[SUMMARY] {summary}", flush=True)


if __name__ == "__main__":
    main()
