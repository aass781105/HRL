"""Replay a fixed HLPPO instance with per-release Gantt and APP probes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "yaml_config" / "HLPPO_smoke_baseline_fixed200.yml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "trained_weights" / "high_level" / "HLPPO_smoke_baseline_fixed200.pth"
ACTION_NAMES = ("HOLD", "PPO", "Greedy", "APP")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scenario", choices=("baseline", "urgent", "burst_cluster"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-app-probes", type=int, default=3)
    parser.add_argument("--no-gantt", action="store_true")
    return parser.parse_args()


def import_project(config_path: Path):
    sys.argv = [sys.argv[0], "--config", str(config_path)]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import numpy as np
    import torch
    from hl_gate_env import (
        HLGateEnv,
        get_hl_action_dim,
        mask_hl_action_logits,
    )
    from hrl_main import compute_composite_objective
    from model.hl_gate_state import (
        HL_GATE_STATE_DIM,
        compute_buffer_slack_stats,
        compute_wip_machine_tail_stats,
        get_hl_gate_state_dim,
    )
    from model.hl_ppo_gate_model import HLPPOGateNet
    from params import configs

    return {
        "np": np,
        "torch": torch,
        "HLGateEnv": HLGateEnv,
        "get_hl_action_dim": get_hl_action_dim,
        "mask_hl_action_logits": mask_hl_action_logits,
        "compute_composite_objective": compute_composite_objective,
        "HL_GATE_STATE_DIM": HL_GATE_STATE_DIM,
        "compute_buffer_slack_stats": compute_buffer_slack_stats,
        "compute_wip_machine_tail_stats": compute_wip_machine_tail_stats,
        "get_hl_gate_state_dim": get_hl_gate_state_dim,
        "HLPPOGateNet": HLPPOGateNet,
        "configs": configs,
    }


def make_model(api, weights_path: Path, device):
    cfg = api["configs"]
    model = api["HLPPOGateNet"](
        obs_dim=api["get_hl_gate_state_dim"](cfg),
        n_actions=api["get_hl_action_dim"](cfg),
        hidden=int(getattr(cfg, "hl_ppo_hidden_dim", 256)),
        num_layers=int(getattr(cfg, "hl_ppo_num_layers", 3)),
        separate_trunks=bool(getattr(cfg, "hl_ppo_separate_trunks", False)),
        actor_hidden=int(getattr(cfg, "hl_ppo_actor_hidden_dim", getattr(cfg, "hl_ppo_hidden_dim", 256))),
        actor_num_layers=int(getattr(cfg, "hl_ppo_actor_num_layers", getattr(cfg, "hl_ppo_num_layers", 3))),
        critic_hidden=int(getattr(cfg, "hl_ppo_critic_hidden_dim", getattr(cfg, "hl_ppo_hidden_dim", 256))),
        critic_num_layers=int(getattr(cfg, "hl_ppo_critic_num_layers", getattr(cfg, "hl_ppo_num_layers", 3))),
        value_hidden=int(getattr(cfg, "hl_ppo_value_hidden_dim", getattr(cfg, "hl_ppo_hidden_dim", 256))),
        value_num_layers=int(getattr(cfg, "hl_ppo_value_num_layers", 1)),
        use_residual=bool(getattr(cfg, "hl_ppo_use_residual", False)),
        use_glu=bool(getattr(cfg, "hl_ppo_use_glu", False)),
        pre_norm=bool(getattr(cfg, "hl_ppo_pre_norm", False)),
        manual_obs_dim=api["HL_GATE_STATE_DIM"],
        ll_embed_raw_dim=int(getattr(cfg, "hl_ll_buffer_embedding_dim", 16))
        if bool(getattr(cfg, "hl_use_ll_buffer_embedding", False))
        else 0,
        ll_embed_proj_dim=int(getattr(cfg, "hl_ll_buffer_projection_dim", 16)),
        initial_release_prob=float(getattr(cfg, "hl_initial_release_prob", -1.0)),
    ).to(device)
    model.load_state_dict(
        api["torch"].load(str(weights_path), map_location=device, weights_only=True)
    )
    model.eval()
    return model


def make_env(api, decision_interval: int):
    cfg = api["configs"]
    return api["HLGateEnv"](
        n_machines=int(cfg.n_m),
        heuristic=str(cfg.scheduler_type),
        interarrival_mean=float(cfg.interarrival_mean),
        burst_K=int(cfg.burst_size),
        event_horizon=int(cfg.event_horizon),
        init_jobs=int(cfg.init_jobs),
        decision_interval_override=int(decision_interval),
    )


def policy_action(api, model, observation, device, action_mask=None):
    torch = api["torch"]
    with torch.inference_mode():
        logits, _ = model(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0).to(device))
        if action_mask is not None:
            logits = api["mask_hl_action_logits"](logits, action_mask)
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return int(probabilities.argmax()), probabilities


def measure_pre_action(api, env) -> dict:
    stats = env._get_buffer_stats(float(env.t_now))
    wip_tail = api["compute_wip_machine_tail_stats"](
        env.orch.machine_free_time, float(env.t_now), int(env.M)
    )
    tail_reference = float(env.orch.tail_slack_reference_time(float(env.t_now)))
    tail_stats = api["compute_buffer_slack_stats"](
        env.orch.buffer, env.all_job_due_dates, reference_time=tail_reference
    )
    greedy_candidates = env.orch.greedy_buffer_candidates(float(env.t_now))
    append_anchor = float(env.orch.append_anchor_reference_time(float(env.t_now)))
    candidate_slacks = []
    candidate_work = 0.0
    for job in env.orch.buffer:
        job_stats = api["compute_buffer_slack_stats"](
            [job], env.all_job_due_dates, reference_time=append_anchor
        )
        slack = float(job_stats["min_slack"])
        if slack > 0.0:
            candidate_slacks.append(slack)
            candidate_work += float(job_stats["total_work"])

    return {
        "event_id": int(env.events_done + 1),
        "time": float(env.t_now),
        "buffer_jobs": int(len(env.orch.buffer)),
        "buffer_min_slack": float(stats["min_slack"]),
        "buffer_avg_slack": float(stats["avg_slack"]),
        "tail_reference_time": tail_reference,
        "tail_slack_min": float(tail_stats["min_slack"]),
        "tail_slack_avg": float(tail_stats["avg_slack"]),
        "tail_negative_count": int(round(
            float(tail_stats["negative_slack_ratio"]) * len(env.orch.buffer)
        )),
        "greedy_eligible_count": len(greedy_candidates),
        "wip_tail_min_slack": float(stats["buffer_wip_tail_min_slack"]),
        "wip_tail_avg_slack": float(stats["buffer_wip_tail_avg_slack"]),
        "wip_avg_machine_last_completion": float(
            wip_tail["avg_machine_last_completion_time"]
        ),
        "append_anchor_time": append_anchor,
        "app_eligible_count": int(len(candidate_slacks)),
        "app_eligible_work": float(candidate_work),
        "app_eligible_min_slack": min(candidate_slacks) if candidate_slacks else 0.0,
        "app_eligible_avg_slack": (
            sum(candidate_slacks) / len(candidate_slacks) if candidate_slacks else 0.0
        ),
        "td_before": float(
            env.orch.get_total_tardiness_estimate(env.all_job_due_dates)
        ),
        "mk_before": float(env._current_plan_makespan(float(env.t_now))),
        "arrival_fingerprint": tuple(
            sorted((int(job_id), round(float(due), 8)) for job_id, due in env.all_job_due_dates.items())
        ),
    }


def plot_release_gantt(env, t_marker: float, path: Path, title: str) -> None:
    from gantt import plot_global_gantt

    rows = [
        dict(
            row,
            phase="history" if float(row["start"]) < float(t_marker) else "newplan",
            due_date=float(env.all_job_due_dates.get(int(row["job"]), 0.0)),
        )
        for row in (env.orch._global_rows + env.orch._last_full_rows)
    ]
    plot_global_gantt(rows, str(path), t_now=t_marker, title=title)


def rollout(api, model, device, seed: int, decision_interval: int,
            force_app_event=None, gantt_dir: Path | None = None,
            force_action_event=None, forced_action=None):
    np = api["np"]
    cfg = api["configs"]
    env = make_env(api, decision_interval)
    observation, reset_info = env.reset(seed=int(seed), options={"needs_baseline": False})
    action_mask = np.asarray(
        reset_info.get("action_mask", np.ones(api["get_hl_action_dim"](cfg))),
        dtype=np.bool_,
    )
    gantt_records = []
    if gantt_dir is not None:
        gantt_dir.mkdir(parents=True, exist_ok=True)
        plot_seq = 0

        def record_gantt(t_marker, event_id, lower_method, result=None, *, flush=False):
            nonlocal plot_seq
            name = (
                f"global_r{plot_seq:03d}_FLUSH.png" if flush
                else "global_r000_t0.png" if plot_seq == 0
                else f"global_r{plot_seq:03d}_t{int(t_marker):05d}.png"
            )
            plot_release_gantt(
                env,
                float(t_marker),
                gantt_dir / name,
                "FLUSH" if flush else "Initial" if plot_seq == 0 else f"Event #{event_id}",
            )
            gantt_records.append({
                "plot_seq": plot_seq,
                "event_id": event_id,
                "time": float(t_marker),
                "lower_method": lower_method,
                "released_job_count": len(result.get("released_job_ids", [])) if result else "",
                "result_event": result.get("event", "") if result else "",
                "image": name,
            })
            plot_seq += 1

        record_gantt(0.0, 0, "INIT")
        original_release = env.orch.event_release_and_reschedule

        def release_with_gantt(t_event, *args, **kwargs):
            result = original_release(t_event, *args, **kwargs)
            flush = kwargs.get("lower_method") == "ppo_append" and kwargs.get("select_buffer") is False
            record_gantt(
                t_event,
                int(env.events_done + 1),
                kwargs.get("lower_method") or "legacy",
                result,
                flush=flush,
            )
            return result

        env.orch.event_release_and_reschedule = release_with_gantt
    trace = []
    done = False
    while not done:
        predicted_action, probs = policy_action(
            api, model, observation, device, action_mask
        )
        pre = measure_pre_action(api, env)
        chosen_action = predicted_action
        forced = (
            force_app_event == pre["event_id"]
            or force_action_event == pre["event_id"]
        )
        if force_app_event == pre["event_id"]:
            chosen_action = 3
        if force_action_event == pre["event_id"]:
            if forced_action is None:
                raise ValueError("forced_action is required with force_action_event")
            chosen_action = int(forced_action)

        observation, reward, done, _, info = env.step(chosen_action)
        action_mask = np.asarray(info.get("action_mask", action_mask), dtype=np.bool_)
        row = {
            **{key: value for key, value in pre.items() if key != "arrival_fingerprint"},
            "predicted_action": predicted_action,
            "predicted_action_name": ACTION_NAMES[predicted_action],
            "executed_action": int(info.get("executed_action", chosen_action)),
            "executed_action_name": ACTION_NAMES[int(info.get("executed_action", chosen_action))],
            "action_forced": int(forced),
            "lower_method": info.get("lower_method") or "HOLD",
            "prob_hold": float(probs[0]),
            "prob_ppo": float(probs[1]),
            "prob_greedy": float(probs[2]),
            "prob_app": float(probs[3]),
            "td_after": float(info.get("actual_td", 0.0)),
            "mk_after": float(info.get("current_mk", 0.0)),
            "release_asd": float(info.get("release_abs_start_time_deviation", 0.0)),
            "release_flip": int(info.get("release_pair_flip_count", 0)),
            "release_machine_change": int(info.get("release_machine_change_count", 0)),
            "reward": float(reward),
            "done": int(done),
            "arrival_fingerprint": pre["arrival_fingerprint"],
        }
        trace.append(row)

    final = env.orch.get_final_kpi_stats(env.all_job_due_dates)
    final_mk = float(final["makespan"])
    final_td = float(final["tardiness"])
    stability = {
        "abs_start_time_deviation": float(env.release_abs_start_time_deviation),
        "pair_flip_count": int(env.release_pair_flip_count),
        "machine_change_count": int(env.release_machine_change_count),
    }
    summary = {
        "instance_seed": int(reset_info["instance_seed"]),
        "scenario": str(reset_info["hl_scenario"]),
        "makespan": final_mk,
        "total_tardiness": final_td,
        "performance_obj": 0.5 * (final_mk + final_td),
        "obj": float(
            api["compute_composite_objective"](
                final_mk,
                final_td,
                stability["abs_start_time_deviation"],
                stability["pair_flip_count"],
                stability["machine_change_count"],
            )
        ),
        "release_count": int(env.release_count),
        **stability,
        "action_counts": {
            name: sum(row["executed_action_name"] == name for row in trace)
            for name in ACTION_NAMES
        },
        "greedy_actions_with_candidates": sum(
            row["executed_action_name"] == "Greedy" and row["greedy_eligible_count"] > 0
            for row in trace
        ),
        "greedy_actions_without_candidates": sum(
            row["executed_action_name"] == "Greedy" and row["greedy_eligible_count"] == 0
            for row in trace
        ),
        "greedy_jobs_selected": sum(
            row["greedy_eligible_count"]
            for row in trace if row["executed_action_name"] == "Greedy"
        ),
        "gantt_count": len(gantt_records),
        "trace": trace,
        "schedule_rows": final_plot_rows(env),
    }
    if gantt_dir is not None:
        write_csv(gantt_dir / "gantt_manifest.csv", gantt_records)
    env.close()
    return summary


def final_plot_rows(env) -> list[dict]:
    rows_by_key = {}
    for row in env.orch._global_rows:
        rows_by_key[(int(row["job"]), int(row["op"]))] = dict(row)
    for row in env.orch._last_full_rows:
        rows_by_key[(int(row["job"]), int(row["op"]))] = dict(row)
    rows = []
    for (job_id, _), row in sorted(rows_by_key.items()):
        row["due_date"] = float(env.all_job_due_dates.get(job_id, 0.0))
        rows.append(row)
    return rows


def choose_app_probe_events(trace: list[dict], horizon: int, limit: int) -> list[int]:
    candidates = [
        row for row in trace
        if row["event_id"] < horizon
        and row["predicted_action"] != 3
        and row["app_eligible_count"] > 0
        and row["buffer_jobs"] >= 2
    ]

    def score(row):
        return (
            int(row["predicted_action"] == 2),
            float(row["app_eligible_work"]),
            int(row["app_eligible_count"]),
            int(row["buffer_jobs"]),
            float(row["app_eligible_avg_slack"]),
        )

    chosen = []
    thirds = [[], [], []]
    for row in candidates:
        phase = min(2, 3 * (int(row["event_id"]) - 1) // max(1, int(horizon)))
        thirds[phase].append(row)
    for phase_rows in thirds:
        if phase_rows and len(chosen) < limit:
            best = max(phase_rows, key=score)
            chosen.append(best)
    for row in sorted(candidates, key=score, reverse=True):
        if len(chosen) >= limit:
            break
        if all(abs(int(row["event_id"]) - int(prev["event_id"])) >= 4 for prev in chosen):
            chosen.append(row)
    return [int(row["event_id"]) for row in chosen]


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_tail_slack_plot(trace: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    events = [row["event_id"] for row in trace]
    fig, (ax_slack, ax_candidates) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    ax_slack.plot(events, [row["tail_slack_min"] for row in trace], label="Greedy-tail min slack")
    ax_slack.plot(events, [row["tail_slack_avg"] for row in trace], label="Greedy-tail avg slack", alpha=0.8)
    ax_slack.plot(events, [row["wip_tail_min_slack"] for row in trace],
                  label="WIP machine-tail min slack", linestyle="--", alpha=0.5)
    ax_slack.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax_slack.set_ylabel("Slack")
    ax_slack.grid(True, alpha=0.25)
    ax_slack.legend()
    ax_candidates.bar(events, [row["app_eligible_count"] for row in trace],
                      width=0.8, color="#c56b2d", label="APP candidates")
    ax_candidates.plot(events, [row["greedy_eligible_count"] for row in trace],
                       color="#276387", linewidth=1.2, label="Greedy candidates (max 5)")
    ax_candidates.set_ylabel("Candidate jobs")
    ax_candidates.set_xlabel("Arrival event")
    ax_candidates.grid(True, axis="y", alpha=0.25)
    ax_candidates.legend()
    fig.suptitle("HLPPO instance: tail slack and APP eligibility")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    weights_path = args.weights.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    api = import_project(config_path)
    cfg = api["configs"]
    seed = int(args.seed if args.seed is not None else getattr(cfg, "hl_ppo_train_seed", cfg.event_seed))
    scenario = args.scenario or str(getattr(cfg, "hl_env_scenario", "baseline")).strip().lower()
    if scenario not in {"baseline", "urgent", "burst_cluster"}:
        raise ValueError(
            "A concrete --scenario is required when the config uses a mixed scenario"
        )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else PROJECT_ROOT / "analysis_results" / f"{config_path.stem}_{scenario}_seed{seed}_replay"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg.event_seed = seed
    cfg.hl_env_scenario = scenario
    cfg.hl_action_mode = "lower_methods"
    cfg.scheduler_type = "PPO"
    cfg.ll_eval_action_selection = "greedy"
    cfg.hl_eval_action_selection = "greedy"
    cfg.greedy_variant = "greedy_swap"
    cfg.fast_mode = True

    device = api["torch"].device(getattr(cfg, "device", "cpu"))
    model = make_model(api, weights_path, device)
    decision_interval = 1
    horizon = int(cfg.event_horizon)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[WEIGHTS] {weights_path}", flush=True)
    print(f"[INSTANCE] {scenario} seed={seed}, events={horizon}, eval_decision_interval=1", flush=True)
    print(f"[OUTPUT] {output_dir}", flush=True)

    policy = rollout(
        api, model, device, seed, decision_interval,
        gantt_dir=None if args.no_gantt else output_dir / "policy" / "gantt",
    )
    if policy["scenario"] != scenario:
        raise RuntimeError(f"Expected {scenario} scenario, got {policy['scenario']!r}")
    if policy["instance_seed"] != seed:
        raise RuntimeError(f"Expected instance seed {seed}, got {policy['instance_seed']}")

    probe_events = choose_app_probe_events(
        policy["trace"], horizon, max(0, int(args.max_app_probes))
    )
    scenarios = [("policy", None, policy)]
    for event_id in probe_events:
        label = f"APP_at_{event_id:03d}"
        branch = rollout(
            api, model, device, seed, decision_interval,
            force_app_event=event_id,
            gantt_dir=None if args.no_gantt else output_dir / label / "gantt",
        )
        base_trace = policy["trace"]
        branch_trace = branch["trace"]
        for index in range(event_id):
            if base_trace[index]["arrival_fingerprint"] != branch_trace[index]["arrival_fingerprint"]:
                raise RuntimeError(f"Arrival stream diverged before APP probe event {event_id}")
        pre_base = base_trace[event_id - 1]
        pre_branch = branch_trace[event_id - 1]
        if abs(float(pre_base["time"]) - float(pre_branch["time"])) > 1e-8:
            raise RuntimeError(f"Counterfactual state did not match baseline at event {event_id}")
        scenarios.append((label, event_id, branch))

    summary_rows = []
    all_trace_rows = []
    base_obj = float(policy["obj"])
    for label, forced_event, result in scenarios:
        schedule_rows = [
            {key: value for key, value in row.items() if key != "phase"}
            for row in result["schedule_rows"]
        ]
        write_csv(output_dir / f"{label}_final_schedule.csv", schedule_rows)
        summary_rows.append({
            "scenario": label,
            "forced_app_event": forced_event if forced_event is not None else "",
            "forced_from_action": (
                ACTION_NAMES[policy["trace"][forced_event - 1]["predicted_action"]]
                if forced_event is not None else ""
            ),
            "app_eligible_count_at_probe": (
                policy["trace"][forced_event - 1]["app_eligible_count"]
                if forced_event is not None else ""
            ),
            "app_eligible_work_at_probe": (
                policy["trace"][forced_event - 1]["app_eligible_work"]
                if forced_event is not None else ""
            ),
            "buffer_jobs_at_probe": (
                policy["trace"][forced_event - 1]["buffer_jobs"]
                if forced_event is not None else ""
            ),
            "makespan": result["makespan"],
            "total_tardiness": result["total_tardiness"],
            "performance_obj": result["performance_obj"],
            "obj": result["obj"],
            "delta_makespan_vs_policy": result["makespan"] - policy["makespan"],
            "delta_tardiness_vs_policy": result["total_tardiness"] - policy["total_tardiness"],
            "delta_obj_vs_policy": result["obj"] - base_obj,
            "abs_start_time_deviation": result["abs_start_time_deviation"],
            "pair_flip_count": result["pair_flip_count"],
            "machine_change_count": result["machine_change_count"],
            "release_count": result["release_count"],
            "gantt_count": result["gantt_count"],
            "greedy_actions_with_candidates": result["greedy_actions_with_candidates"],
            "greedy_actions_without_candidates": result["greedy_actions_without_candidates"],
            "greedy_jobs_selected": result["greedy_jobs_selected"],
            **{f"count_{key.lower()}": value for key, value in result["action_counts"].items()},
        })
        for row in result["trace"]:
            all_trace_rows.append({"scenario": label, **{
                key: value for key, value in row.items() if key != "arrival_fingerprint"
            }})

    write_csv(output_dir / "policy_event_trace.csv", policy["trace"])
    write_csv(output_dir / "rollout_event_traces.csv", all_trace_rows)
    write_csv(output_dir / "scenario_summary.csv", summary_rows)
    save_tail_slack_plot(policy["trace"], output_dir / "tail_slack_trace.png")

    app_requests = [row for row in policy["trace"] if row["predicted_action"] == 3]
    no_candidate_app = [row for row in app_requests if row["app_eligible_count"] == 0]
    app_available = [row for row in policy["trace"] if row["app_eligible_count"] > 0]
    policy_action_counts = policy["action_counts"]
    app_diagnostics = {
        "events_with_app_candidates": len(app_available),
        "total_app_candidate_job_opportunities": sum(
            row["app_eligible_count"] for row in policy["trace"]
        ),
        "app_chosen_when_available": sum(
            row["predicted_action"] == 3 for row in app_available
        ),
        "app_available_but_policy_chose_ppo": sum(
            row["predicted_action"] == 1 for row in app_available
        ),
        "app_available_but_policy_chose_greedy": sum(
            row["predicted_action"] == 2 for row in app_available
        ),
        "app_available_but_policy_chose_hold": sum(
            row["predicted_action"] == 0 for row in app_available
        ),
        "app_action_count": int(policy_action_counts["APP"]),
        "app_action_without_candidates": len(no_candidate_app),
        "max_app_candidates_at_event": max(
            (row["app_eligible_count"] for row in policy["trace"]), default=0
        ),
    }
    metadata = {
        "config": str(config_path),
        "weights": str(weights_path),
        "scenario": policy["scenario"],
        "instance_seed": seed,
        "training_instance_episodes": int(getattr(cfg, "hl_ppo_instance_episodes", 0)),
        "evaluation_decision_interval": decision_interval,
        "policy_metrics": {
            key: value for key, value in policy.items()
            if key not in {"trace", "schedule_rows"}
        },
        "app_probe_events": probe_events,
        "app_diagnostics": app_diagnostics,
        "notes": "Each APP counterfactual replaces the policy's selected action at one APP-eligible event; all other decisions use deterministic policy argmax. Terminal buffer cleanup is included in final KPIs.",
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print("[POLICY] " + json.dumps(summary_rows[0], ensure_ascii=False), flush=True)
    print(f"[APP_PROBES] {probe_events}", flush=True)
    print("[APP_DIAGNOSTICS] " + json.dumps(app_diagnostics, ensure_ascii=False), flush=True)
    for row in summary_rows[1:]:
        print("[COUNTERFACTUAL] " + json.dumps(row, ensure_ascii=False), flush=True)
    print(f"[ARTIFACTS] {output_dir}", flush=True)


if __name__ == "__main__":
    main()
