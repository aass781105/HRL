"""Evaluate a due-date HRL checkpoint with a decision at every event."""

import argparse
from functools import wraps
from pathlib import Path
import sys

from evaluate_hlppo_fixed_training_instance import PROJECT_ROOT, import_project, make_env, make_model, write_csv


def scheduled_finishes(plan):
    finishes = {}
    for row in plan:
        job = int(row["job"])
        finishes[job] = max(finishes.get(job, 0.0), float(row["end"]))
    return finishes


def capture_event_trace(env, names, objective, *, greedy_diagnostics=False):
    """Record each mixed event, including the auto-HOLD arrivals inside step()."""
    rows = []
    execute = env._execute_mixed_event
    ppo = names.index("PPO") if greedy_diagnostics else None
    greedy = names.index("Greedy") if greedy_diagnostics else None

    @wraps(execute)
    def record(action):
        changes = env._pending_due_changes
        actor_decision = env._mixed_event_requires_decision()
        before_release_count = env.release_count
        td_before_action = env.orch.get_total_tardiness_estimate(env.all_job_due_dates)
        diagnostics = {}
        old_td = {}
        if greedy_diagnostics:
            mask = env.get_action_mask()
            diagnostics.update(PPO_Allowed=bool(mask[ppo]), Greedy_Allowed=bool(mask[greedy]))
            if action == greedy:
                plan = env.orch._last_full_rows
                flexible = {int(r["job"]) for r in plan if float(r["start"]) > float(env.t_now)}
                finishes = scheduled_finishes(plan)
                # Due changes have already been applied before the policy sees this event.
                old_td = {job: max(0.0, finishes[job] - env.all_job_due_dates[job]) for job in flexible}
        reward, info, done = execute(action)
        if greedy_diagnostics:
            diagnostics.update(Terminal=bool(done), WIP_Greedy_TD_Delta="")
            if action == greedy and not done:
                finishes = scheduled_finishes(env.orch._last_full_rows) if old_td else {}
                diagnostics["WIP_Greedy_TD_Delta"] = sum(
                    max(0.0, finishes[job] - env.all_job_due_dates[job]) - before
                    for job, before in old_td.items()
                )
        td = info["actual_td"]
        mk = info["current_mk"]
        raw_sc = (env.release_abs_start_time_deviation, env.release_pair_flip_count,
                  env.release_machine_change_count)
        rows.append(dict(
            Event=len(rows) + 1, Time=info["time"], Arrival_Event=info["event_id"],
            Is_Arrival=info["is_arrival"],
            Due_Event_IDs=";".join(str(c["event_id"]) for c in changes),
            Due_Direction=";".join(c["direction"] for c in changes),
            Due_Job_IDs=";".join(str(c["job_id"]) for c in changes),
            Due_TD_Delta=info["due_date_td_change"],
            Actor_Decision=actor_decision, Requested_Action=names[info["requested_action"]],
            Action=names[info["executed_action"]],
            Releases=env.release_count - before_release_count,
            Repaired_Job_IDs=";".join(str(jid) for jid in info["repaired_job_ids"]),
            MK=mk, TD_Before_Action=td_before_action, TD=td,
            SC_Added=info["release_stability_cost"], SC=info["stability_cost_total"],
            OBJ=objective(mk, td, *raw_sc),
            **diagnostics,
        ))
        return reward, info, done

    env._execute_mixed_event = record
    return rows


def plot_event_trace(rows, output, scenario, seed, due_range):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    styles = {
        "MK": ("Projected MK", "#2c4f69"),
        "TD": ("Projected TD", "#a03d35"),
        "SC": ("Cumulative SC", "#706642"),
        "OBJ": ("Current OBJ", "#126a70"),
    }
    due_styles = {"advance": ("v", "#9e3051"), "delay": ("^", "#526072")}
    action_styles = {
        "HOLD": (0, "#a3aeb4", "o", True),
        "Greedy": (1, "#b24c1e", "o", False),
        "PPO": (2, "#126a70", "o", True),
        "Terminal PPO": (2, "#126a70", "s", True),
    }
    by_action = {action: [] for action in action_styles}
    for row in rows:
        action = row["Action"]
        if action == "PPO" and row["Requested_Action"] == "HOLD":
            action = "Terminal PPO"
        by_action[action].append(row)

    def draw_action(ax, action, values):
        _, color, marker, filled = action_styles[action]
        selected = by_action[action]
        ax.scatter([r["Event"] for r in selected], values, marker=marker,
                   s=9 if action == "HOLD" else 24,
                   facecolors=color if filled else "white", edgecolors=color,
                   linewidths=1.05, alpha=0.65 if action == "HOLD" else 1.0, zorder=6)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 9.2),
                             gridspec_kw={"height_ratios": [1, 1.2, 1, 1.2, 0.68]})
    fig.subplots_adjust(left=0.098, right=0.976, top=0.873, bottom=0.105, hspace=0.24)
    n_arrivals = sum(r["Is_Arrival"] for r in rows)
    n_changes = sum(len(r["Due_Direction"].split(";")) for r in rows if r["Due_Direction"])
    fig.text(0.098, 0.971, f"HRL event trace | {scenario.replace('_', ' ').title()} | Seed {seed}",
             fontsize=18, fontweight="bold", va="top")
    fig.text(0.098, 0.936, f"Normal due factor {due_range}   /   {n_arrivals} arrivals   /   "
             f"{n_changes} applied due-date changes", color="#4a5660", va="top")

    x = [r["Event"] for r in rows]
    for ax, (key, (label, color)) in zip(axes, styles.items()):
        ax.step(x, [r[key] for r in rows], where="post", color=color, linewidth=1.6)
        ax.set_ylabel(label)
        for action in ("PPO", "Greedy", "Terminal PPO"):
            draw_action(ax, action, [r[key] for r in by_action[action]])
    for direction, (marker, color) in due_styles.items():
        positions = [r["Event"] for r in rows if direction in r["Due_Direction"].split(";")]
        axes[0].scatter(positions, [1.035] * len(positions), marker=marker, s=24, color=color,
                        transform=axes[0].get_xaxis_transform(), clip_on=False, zorder=5)
    handles = [
        Line2D([], [], label=action, color=color, marker=marker,
               markerfacecolor=color if filled else "white", linestyle="None", markersize=5)
        for action, (_, color, marker, filled) in action_styles.items() if action != "HOLD"
    ]
    handles.extend(Line2D([], [], label=f"Due date {direction}", color=color, marker=marker,
                          linestyle="None", markersize=5)
                   for direction, (marker, color) in due_styles.items())
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.927),
               ncol=len(handles), fontsize=9, frameon=False)
    for action, (level, *_) in action_styles.items():
        draw_action(axes[-1], action, [level] * len(by_action[action]))
    axes[-1].set_yticks([0, 1, 2], ["HOLD", "Greedy", "PPO"])
    axes[-1].set_ylim(-0.55, 2.55)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6e8", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#a8b3b8")
    axes[-1].set_xlim(0, len(rows) + 1)
    axes[-1].set_xlabel("Event index (arrivals and due-date changes)")
    fig.text(0.098, 0.034, "Lines show the plan after each event. Evaluation decides at every event (interval 1).",
             fontsize=9, color="#4a5660")
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Defaults to hl_ppo_model_path in the YAML")
    parser.add_argument("--scenario", choices=("baseline", "urgent", "burst_cluster"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--event-trace", action="store_true", help="Save per-event CSV and timeline PNG")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    # params is initialized once; preserve the device override before loading helpers.
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params
    from hl_gate_env import get_hl_action_names

    api = import_project(args.config)
    cfg = params.configs
    if not cfg.hl_due_date_change_count:
        parser.error("The YAML must enable due-date events")
    torch = api["torch"]
    device = torch.device(cfg.device)
    weights = args.weights or Path(cfg.hl_ppo_model_path.replace("\\", "/"))
    model = make_model(api, weights, device)
    decision_interval = 1
    env = make_env(api, decision_interval)
    env.scenario_override = args.scenario
    names = get_hl_action_names(cfg)
    trace = (
        capture_event_trace(env, names, api["compute_composite_objective"])
        if args.event_trace else None
    )
    counts = {name: 0 for name in names}
    total_return = 0.0
    try:
        obs, info = env.reset(seed=args.seed)
        with torch.inference_mode():
            while True:
                logits, _ = model(torch.as_tensor(obs, device=device).unsqueeze(0))
                masked = api["mask_hl_action_logits"](logits, info["action_mask"])
                action = int(masked.argmax(dim=-1).item())
                obs, reward, terminated, truncated, info = env.step(action)
                total_return += reward
                counts[names[info["executed_action"]]] += 1
                if terminated or truncated:
                    break
        stats = env.orch.get_final_kpi_stats(env.all_job_due_dates)
        raw_sc = (env.release_abs_start_time_deviation, env.release_pair_flip_count,
                  env.release_machine_change_count)
        summary = dict(
            Scenario=args.scenario, Seed=args.seed, Decision_Interval=decision_interval,
            MK=stats["makespan"], TD=stats["tardiness"],
            SC=env.release_stability_cost_total,
            OBJ=api["compute_composite_objective"](stats["makespan"], stats["tardiness"], *raw_sc),
            Return=total_return, Arrivals=env.events_done,
            Due_Events_Planned=info["due_date_events_planned"],
            Due_Events_Applied=info["due_date_events_applied"],
            **{f"{name}_Count": n for name, n in counts.items()},
        )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_csv(args.output_dir / "summary.csv", [summary])
        write_csv(args.output_dir / "due_date_events.csv", env.due_date_event_log)
        if trace is not None:
            write_csv(args.output_dir / "event_trace.csv", trace)
            plot_event_trace(trace, args.output_dir / "event_trace.png", args.scenario, args.seed,
                             f"{cfg.hl_due_date_k_normal_low:g}-{cfg.hl_due_date_k_normal_high:g}")
        print(summary)
    finally:
        env.close()


if __name__ == "__main__":
    main()
