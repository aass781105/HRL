"""Compare PPO and APP from identical high-level decision states."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_baseline_fixed200.yml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "trained_weights" / "high_level" / "HLPPO_smoke_baseline_fixed200.pth"
ACTION_NAMES = ("HOLD", "PPO", "Greedy", "APP")
PRE_STATE_KEYS = (
    "time",
    "buffer_jobs",
    "mk_before",
    "td_before",
    "greedy_eligible_count",
    "app_eligible_count",
    "arrival_fingerprint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scenario", type=str, default=None,
                        help="Override the scenario in the YAML configuration.")
    parser.add_argument("--events", type=int, nargs="*", default=None,
                        help="Decision events to compare; defaults to every PPO choice in the policy rollout.")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify_same_state(reference: dict, branch: dict, event_id: int) -> None:
    for key in PRE_STATE_KEYS:
        expected, actual = reference[key], branch[key]
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            equal = math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=1e-9)
        else:
            equal = expected == actual
        if not equal:
            raise RuntimeError(
                f"Pre-action state mismatch at event {event_id}, field {key}: "
                f"{expected!r} != {actual!r}"
            )


def terminal_row(event_id: int, method: str, result: dict, step: dict) -> dict:
    return {
        "event_id": event_id,
        "method": method,
        "makespan": result["makespan"],
        "total_tardiness": result["total_tardiness"],
        "performance_obj": result["performance_obj"],
        "stability_obj": result["obj"] - result["performance_obj"],
        "obj": result["obj"],
        "abs_start_time_deviation": result["abs_start_time_deviation"],
        "pair_flip_count": result["pair_flip_count"],
        "machine_change_count": result["machine_change_count"],
        "event_makespan_before": step["mk_before"],
        "event_makespan_after": step["mk_after"],
        "event_td_estimate_before": step["td_before"],
        "event_td_estimate_after": step["td_after"],
        "event_release_asd": step["release_asd"],
        "event_release_flip": step["release_flip"],
        "event_release_machine_change": step["release_machine_change"],
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    weights_path = args.weights.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    sys.path.insert(0, str(ANALYSIS_DIR))
    import evaluate_hlppo_fixed_training_instance as replay

    api = replay.import_project(config_path)
    cfg = api["configs"]
    seed = int(args.seed if args.seed is not None else getattr(cfg, "hl_ppo_train_seed", cfg.event_seed))
    cfg.event_seed = seed
    scenario = str(args.scenario or getattr(cfg, "hl_env_scenario", "baseline"))
    cfg.hl_env_scenario = scenario
    cfg.hl_action_mode = "lower_methods"
    cfg.scheduler_type = "PPO"
    cfg.ll_eval_action_selection = "greedy"
    cfg.hl_eval_action_selection = "greedy"
    cfg.greedy_variant = "greedy_swap"
    cfg.fast_mode = True

    device = api["torch"].device(getattr(cfg, "device", "cpu"))
    model = replay.make_model(api, weights_path, device)
    decision_interval = 1
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else PROJECT_ROOT / "analysis_results" / "ppo_vs_app_same_state_baseline"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INSTANCE] {scenario} seed={seed}, decision_interval=1", flush=True)
    print(f"[WEIGHTS] {weights_path}", flush=True)
    print("[RUN] Replaying the policy without plotting", flush=True)
    baseline = replay.rollout(api, model, device, seed, decision_interval)
    if baseline["scenario"] != scenario or baseline["instance_seed"] != seed:
        raise RuntimeError("Baseline rollout did not reproduce the requested instance")

    events = args.events
    if events is None:
        events = [
            int(row["event_id"])
            for row in baseline["trace"]
            if row["executed_action_name"] == "PPO"
        ]
    events = sorted(set(int(event) for event in events))
    if not events:
        raise RuntimeError("No PPO decision events were selected")

    paired_rows = []
    detail_rows = []
    trace_rows = []
    for event_id in events:
        if not 1 <= event_id <= len(baseline["trace"]):
            raise ValueError(f"Event {event_id} is outside the rollout")
        base_step = baseline["trace"][event_id - 1]
        if base_step["executed_action_name"] != "PPO":
            raise ValueError(
                f"Event {event_id} is not a PPO decision in the baseline policy: "
                f"{base_step['executed_action_name']}"
            )

        print(f"[RUN] Event {event_id}: forcing APP from the same pre-action state", flush=True)
        app_branch = replay.rollout(
            api,
            model,
            device,
            seed,
            decision_interval,
            force_action_event=event_id,
            forced_action=3,
        )
        app_step = app_branch["trace"][event_id - 1]
        verify_same_state(base_step, app_step, event_id)
        if app_step["executed_action_name"] != "APP":
            raise RuntimeError(f"APP was not executed at event {event_id}")
        for index in range(event_id - 1):
            if baseline["trace"][index]["executed_action"] != app_branch["trace"][index]["executed_action"]:
                raise RuntimeError(f"Action history diverged before event {event_id}")

        ppo_terminal = terminal_row(event_id, "PPO", baseline, base_step)
        app_terminal = terminal_row(event_id, "APP", app_branch, app_step)
        state = {
            "event_id": event_id,
            "decision_time": base_step["time"],
            "time_over_mk": base_step["time"] / base_step["mk_before"]
            if base_step["mk_before"] else 0.0,
            "mk_before": base_step["mk_before"],
            "td_estimate_before": base_step["td_before"],
            "buffer_jobs": base_step["buffer_jobs"],
            "greedy_eligible_count": base_step["greedy_eligible_count"],
            "app_eligible_count": base_step["app_eligible_count"],
            "app_eligible_work": base_step["app_eligible_work"],
            "prob_ppo": base_step["prob_ppo"],
            "prob_greedy": base_step["prob_greedy"],
            "prob_app": base_step["prob_app"],
        }
        paired = dict(state)
        for metric in (
            "makespan", "total_tardiness", "performance_obj", "stability_obj", "obj",
            "abs_start_time_deviation", "pair_flip_count", "machine_change_count",
        ):
            ppo_value = float(ppo_terminal[metric])
            app_value = float(app_terminal[metric])
            paired[f"ppo_{metric}"] = ppo_value
            paired[f"app_{metric}"] = app_value
            paired[f"delta_app_minus_ppo_{metric}"] = app_value - ppo_value
        paired_rows.append(paired)
        detail_rows.extend((dict(state, **ppo_terminal), dict(state, **app_terminal)))
        trace_rows.extend(
            dict(scenario=f"event_{event_id}_{method}", **{
                key: value for key, value in row.items() if key != "arrival_fingerprint"
            })
            for method, result in (("PPO", baseline), ("APP", app_branch))
            for row in result["trace"]
        )
        print(
            "[PAIR] " + json.dumps({
                "event_id": event_id,
                "app_minus_ppo_obj": paired["delta_app_minus_ppo_obj"],
                "app_minus_ppo_td": paired["delta_app_minus_ppo_total_tardiness"],
                "app_minus_ppo_stability_obj": paired["delta_app_minus_ppo_stability_obj"],
            }),
            flush=True,
        )

    write_csv(output_dir / "paired_terminal_comparison.csv", paired_rows)
    write_csv(output_dir / "paired_action_details.csv", detail_rows)
    write_csv(output_dir / "paired_rollout_traces.csv", trace_rows)
    metadata = {
        "config": str(config_path),
        "weights": str(weights_path),
        "scenario": baseline["scenario"],
        "instance_seed": seed,
        "decision_interval": decision_interval,
        "paired_events": events,
        "comparison": "Same pre-action state; force APP once, then follow deterministic policy argmax.",
        "baseline_terminal_metrics": {
            key: value for key, value in baseline.items()
            if key not in {"trace", "schedule_rows"}
        },
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"[ARTIFACTS] {output_dir}", flush=True)


if __name__ == "__main__":
    main()
