"""Replay one fixed HLPPO instance and report actual Greedy releases/slacks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    weights_path = args.weights.resolve()
    output_dir = args.output_dir.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    sys.path.insert(0, str(ANALYSIS_DIR))
    import evaluate_hlppo_fixed_training_instance as replay

    api = replay.import_project(config_path)
    cfg = api["configs"]
    scenario = str(getattr(cfg, "hl_env_scenario", "baseline"))
    cfg.event_seed = int(args.seed)
    cfg.hl_action_mode = "lower_methods"
    cfg.scheduler_type = "PPO"
    cfg.ll_eval_action_selection = "greedy"
    cfg.hl_eval_action_selection = "greedy"
    cfg.greedy_variant = "greedy_swap"
    cfg.fast_mode = True

    output_dir.mkdir(parents=True, exist_ok=True)
    device = api["torch"].device(getattr(cfg, "device", "cpu"))
    model = replay.make_model(api, weights_path, device)
    greedy_events: list[dict] = []
    greedy_jobs: list[dict] = []
    original_make_env = replay.make_env

    def instrumented_make_env(project_api, decision_interval):
        env = original_make_env(project_api, decision_interval)
        original_reset = env.reset

        def reset_and_instrument(*reset_args, **reset_kwargs):
            reset_result = original_reset(*reset_args, **reset_kwargs)
            original_release = env.orch.event_release_and_reschedule

            def release_with_greedy_details(t_event, *release_args, **kwargs):
                if kwargs.get("lower_method") != "greedy_insertion":
                    return original_release(t_event, *release_args, **kwargs)

                event_id = int(env.events_done + 1)
                reference = float(env.orch.tail_slack_reference_time(t_event))
                candidates = list(env.orch.greedy_buffer_candidates(t_event))
                candidate_details = []
                for rank, job in enumerate(candidates, start=1):
                    # Match the selector's exact slack calculation (including its due-date fallback).
                    stats = api["compute_buffer_slack_stats"](
                        [job], reference_time=reference
                    )
                    meta = getattr(job, "meta", {}) or {}
                    candidate_details.append({
                        "rank": rank,
                        "job_id": int(job.job_id),
                        "tail_slack": float(stats["avg_slack"]),
                        "due_date": float(env.all_job_due_dates.get(
                            int(job.job_id), meta.get("due_date", reference)
                        )),
                        "remaining_work": float(stats["total_work"]),
                    })

                result = original_release(t_event, *release_args, **kwargs)
                released_ids = [int(job_id) for job_id in result.get("released_job_ids", [])]
                released_set = set(released_ids)
                selected = [item for item in candidate_details if item["job_id"] in released_set]
                greedy_events.append({
                    "scenario": scenario,
                    "event_id": event_id,
                    "time": float(t_event),
                    "tail_reference_time": reference,
                    "eligible_candidate_count": len(candidates),
                    "inserted_job_count": len(released_ids),
                    "inserted_job_ids": ";".join(map(str, released_ids)),
                    "inserted_tail_slacks": ";".join(
                        f"{item['tail_slack']:.6f}" for item in selected
                    ),
                })
                for item in candidate_details:
                    if item["job_id"] in released_set:
                        greedy_jobs.append({
                            "scenario": scenario,
                            "event_id": event_id,
                            "time": float(t_event),
                            "tail_reference_time": reference,
                            **item,
                        })
                return result

            env.orch.event_release_and_reschedule = release_with_greedy_details
            return reset_result

        env.reset = reset_and_instrument
        return env

    replay.make_env = instrumented_make_env
    summary = replay.rollout(
        api, model, device, int(args.seed), decision_interval=1
    )
    if summary["scenario"] != scenario or summary["instance_seed"] != int(args.seed):
        raise RuntimeError(
            f"Replay mismatch: expected {scenario}/{args.seed}, got "
            f"{summary['scenario']}/{summary['instance_seed']}"
        )

    inserted_slacks = [row["tail_slack"] for row in greedy_jobs]
    result = {
        "scenario": scenario,
        "instance_seed": int(args.seed),
        "config": str(config_path),
        "weights": str(weights_path),
        "decision_interval": 1,
        "greedy_decisions": len(greedy_events),
        "greedy_decisions_with_insertions": sum(
            row["inserted_job_count"] > 0 for row in greedy_events
        ),
        "inserted_job_count": len(greedy_jobs),
        "inserted_jobs_per_greedy_decision": (
            len(greedy_jobs) / len(greedy_events) if greedy_events else 0.0
        ),
        "inserted_jobs_per_nonempty_greedy_decision": (
            len(greedy_jobs) / sum(row["inserted_job_count"] > 0 for row in greedy_events)
            if any(row["inserted_job_count"] > 0 for row in greedy_events) else 0.0
        ),
        "max_inserted_per_decision": max(
            (row["inserted_job_count"] for row in greedy_events), default=0
        ),
        "inserted_tail_slack_mean": (
            sum(inserted_slacks) / len(inserted_slacks) if inserted_slacks else None
        ),
        "inserted_tail_slack_min": min(inserted_slacks) if inserted_slacks else None,
        "inserted_tail_slack_max": max(inserted_slacks) if inserted_slacks else None,
        "policy_action_counts": summary["action_counts"],
    }
    write_csv(output_dir / "greedy_release_events.csv", greedy_events)
    write_csv(output_dir / "greedy_inserted_jobs.csv", greedy_jobs)
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
