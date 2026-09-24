"""Run fixed smoke-environment rule baselines with per-event release logs.

The runner reuses the same dynamic world and lower-level dispatch used by
``hrl_main.py``. It evaluates deterministic high-level policies on the
baseline slot of the smoke configuration:

* raw Buffer slack < 0 -> PPO_RESCHEDULE, otherwise HOLD;
* Configured tail-reference slack < 0 -> GREEDY_INSERTION, otherwise HOLD;
* Configured tail-reference slack < 0 -> GREEDY_INSERTION, otherwise when
  Buffer jobs > 5 -> PPO_APPEND, otherwise HOLD.
  PPO_APPEND fixes the plan prefix at its configured anchor over the
  reschedulable segment, then jointly re-schedules the old suffix and
  positive-slack buffer work with PPO. Each Greedy call selects at most five
  negative-slack jobs.

Each run enables the extended ``*_ppo_release_log.csv`` format, which writes
one row per arrival event plus INIT and END rows.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_3scenarios_fixed100.yml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "analysis_results" / "hl_smoke_rules"
SUPPORTED_STRATEGIES = (
    "slack0_ppo_reschedule",
    "slack_greedy_only",
    "tail_slack_greedy_buffer5_append_hold",
)
DEFAULT_STRATEGIES = (
    "slack0_ppo_reschedule",
    "slack_greedy_only",
    "tail_slack_greedy_buffer5_append_hold",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario",
        choices=("baseline", "urgent", "burst_cluster"),
        default="baseline",
        help="Concrete high-level environment scenario to evaluate.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--append-anchor-ratio",
        type=float,
        default=None,
        help="Override the APP-only makespan anchor ratio without changing tail-slack state/rule calculations.",
    )
    parser.add_argument(
        "--tail-slack-ratio",
        type=float,
        default=None,
        help="Override the tail-slack state/rule makespan reference ratio.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=SUPPORTED_STRATEGIES,
        default=list(DEFAULT_STRATEGIES),
    )
    return parser.parse_args()


def import_project_modules(config_path: Path):
    # params.py parses the process arguments during import.
    sys.argv = [sys.argv[0], "--config", str(config_path.resolve())]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import hrl_main  # noqa: WPS433, E402
    from params import configs  # noqa: E402

    return hrl_main, configs


def configure_strategy(
    configs,
    strategy: str,
    seed: int,
    scenario: str,
    output_dir: Path,
    append_anchor_ratio: float | None = None,
    tail_slack_ratio: float | None = None,
) -> None:
    configs.hl_env_scenario = scenario
    configs.hl_env_scenario_resolved = scenario
    configs.event_seed = int(seed)
    # Rule-based evaluation always makes a decision on every arrival.
    configs.hl_gate_decision_interval = 1
    configs.hl_action_mode = "lower_methods"
    configs.scheduler_type = "PPO"
    configs.ll_eval_action_selection = "greedy"
    if strategy == "tail_slack_greedy_buffer5_append_hold":
        # Use the current production Greedy + Swap settings from the YAML.
        configs.greedy_variant = "greedy_swap"
    else:
        configs.greedy_variant = "repair"
        configs.greedy_repair_passes = 2
        configs.greedy_repair_max_candidates = 3
        configs.greedy_repair_time_budget_sec = None
    # Keep the full event snapshots so every release also gets a global Gantt chart.
    configs.fast_mode = False
    configs.disable_main_baseline = True
    configs.hl_release_log_all_steps = True
    configs.plot_global_dir = output_dir.resolve().as_posix()
    # Keep generated CSV/Gantt basenames short on Windows.  The full strategy
    # name remains in the containing directory and summary CSV.
    output_slug = {
        "slack0_ppo_reschedule": "slack0_ppo",
        "slack_greedy_only": "slack_greedy",
        "tail_slack_greedy_buffer5_append_hold": "tail_gapp",
    }[strategy]
    if append_anchor_ratio is not None:
        configs.hl_append_anchor_makespan_ratio = float(append_anchor_ratio)
    if tail_slack_ratio is not None:
        configs.hl_tail_slack_makespan_ratio = float(tail_slack_ratio)
    if strategy == "tail_slack_greedy_buffer5_append_hold":
        suffix = ""
        if tail_slack_ratio is not None:
            suffix += f"_t{float(tail_slack_ratio):g}"
        if append_anchor_ratio is not None:
            suffix += f"_a{float(append_anchor_ratio):g}"
        if suffix:
            output_slug = f"tail_gapp{suffix}".replace(".", "p")
    configs.plot_run_name = output_slug

    if strategy == "slack0_ppo_reschedule":
        configs.hl_gate_policy = "slack_threshold"
        configs.hl_buffer_slack_release_threshold = 0.0
    elif strategy == "slack_greedy_only":
        configs.hl_gate_policy = "slack_greedy_only"
    elif strategy == "tail_slack_greedy_buffer5_append_hold":
        configs.hl_gate_policy = "tail_slack_buffer_append"
        configs.hl_tail_slack_buffer_append_threshold = 5.0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def run_strategy(
    hrl_main,
    configs,
    strategy: str,
    seed: int,
    scenario: str,
    output_root: Path,
    append_anchor_ratio: float | None = None,
    tail_slack_ratio: float | None = None,
) -> dict:
    output_dir = output_root / strategy
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_strategy(
        configs,
        strategy,
        seed,
        scenario,
        output_dir,
        append_anchor_ratio,
        tail_slack_ratio,
    )

    final_mk, stats = hrl_main.run_event_driven_until_nevents(
        max_events=int(configs.event_horizon),
        interarrival_mean=float(configs.interarrival_mean),
        burst_K=int(configs.burst_size),
        plot_global_dir=output_dir.resolve().as_posix(),
        write_outputs=True,
        seed_override=int(seed),
        sample_seed_override=int(seed),
    )
    row = {
        "strategy": strategy,
        "seed": int(seed),
        "scenario": scenario,
        "makespan": float(final_mk),
        "total_tardiness": float(stats["total_tardiness"]),
        "obj": float(stats["objective"]),
        "performance_obj": float(stats["performance_objective"]),
        "abs_start_time_deviation": float(stats["abs_start_time_deviation"]),
        "pair_flip_count": int(stats["pair_flip_count"]),
        "machine_change_count": int(stats["machine_change_count"]),
        "release_count": int(stats["release_count"]),
        "elapsed_time_sec": float(stats["elapsed_time_sec"]),
        "output_dir": str(stats["output_dir"] or output_dir),
    }
    return row


def write_summary(output_root: Path, rows: list[dict]) -> Path:
    path = output_root / "strategy_summary.csv"
    fields = [
        "strategy",
        "seed",
        "scenario",
        "makespan",
        "total_tardiness",
        "obj",
        "performance_obj",
        "abs_start_time_deviation",
        "pair_flip_count",
        "machine_change_count",
        "release_count",
        "elapsed_time_sec",
        "output_dir",
    ]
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
    rows = []
    print(f"[OUTPUT] {output_root}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[ENV] scenario={args.scenario} seed={int(args.seed)}", flush=True)

    for strategy in args.strategies:
        print(f"[RUN] {strategy}", flush=True)
        row = run_strategy(
            hrl_main,
            configs,
            strategy,
            int(args.seed),
            args.scenario,
            output_root,
            args.append_anchor_ratio,
            args.tail_slack_ratio,
        )
        rows.append(row)
        print(
            f"[DONE] {strategy} MK={row['makespan']:.3f} "
            f"TD={row['total_tardiness']:.3f} OBJ={row['obj']:.3f} "
            f"ASD={row['abs_start_time_deviation']:.3f} "
            f"Flip={row['pair_flip_count']} MCh={row['machine_change_count']}",
            flush=True,
        )

    summary_path = write_summary(output_root, rows)
    print(f"[SUMMARY] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
