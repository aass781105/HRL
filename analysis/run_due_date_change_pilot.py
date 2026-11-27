"""Paired evaluation of pre-sampled due-date changes with the existing HRL policy."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

from evaluate_hlppo_fixed_training_instance import (
    PROJECT_ROOT, import_project, make_env, make_model, policy_action,
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def complete_times(orch):
    result = dict(orch._job_history_finishes)
    for row in orch._last_full_rows:
        jid = int(row["job"])
        result[jid] = max(result.get(jid, 0.0), float(row["end"]))
    return result


def make_changes(arrivals, rng, count):
    start = min(value[0] for value in arrivals.values())
    end = max(value[0] for value in arrivals.values())
    directions = [1] * (count // 2) + [-1] * (count // 2)
    rng.shuffle(directions)
    used = set()
    events = []
    # Match the retrospective estimate: sample time first, then an eligible job.
    while len(events) < count:
        t = float(rng.uniform(start, end))
        candidates = [i for i, (a, d, _) in arrivals.items() if a <= t < d and i not in used]
        if not candidates:
            continue
        jid = int(rng.choice(candidates))
        used.add(jid)
        old_due = arrivals[jid][1]
        p = float(rng.choice((0.1, 0.3, 0.5)))
        sign = directions[len(events)]
        events.append((t, jid, sign, p, old_due + sign * p * (old_due - t)))
    return sorted(events)


def rollout(api, model, device, scenario, seed, changes, online_rng=None, cadence=None, *,
            conditional=False, record_trace=False, include_buffer_targets=True):
    from hl_gate_env import get_hl_action_names, lower_method_for_action, release_with_lower_method

    if conditional:
        from hrl_main import should_release_slack_threshold
    if record_trace:
        if cadence is None and not conditional:
            raise ValueError("Event tracing supports rule-based PPO rollouts only")
        from model.hl_gate_state import compute_buffer_slack_stats

    env = make_env(api, 1)
    env.scenario_override = scenario
    env.reset(seed=seed, options={"needs_baseline": False})
    advance_arrival = env._advance_to_next_arrival
    # Delay the next arrival until its timestamp, so changes cannot see future jobs.
    env._advance_to_next_arrival = lambda: None
    horizon = env.event_horizon
    seen = set(env.all_job_due_dates) - {int(j.job_id) for j in env.orch.buffer}
    arrivals = {}
    audits = []
    releases = []
    trace = []
    actions = Counter()
    changed_jobs = set()
    names = get_hl_action_names(api["configs"])
    ci = 0

    def pre_event(time):
        return dict(
            TD_Before=env.orch.get_total_tardiness_estimate(env.all_job_due_dates),
            Buffer_Jobs_Before=len(env.orch.buffer),
            Negative_Slack_Before=compute_buffer_slack_stats(
                env.orch.buffer, env.all_job_due_dates, time,
            )["negative_slack_count"],
        )

    for step in range(horizon):
        arrival_t = float(env.t_now)
        for job in env.orch.buffer:
            jid = int(job.job_id)
            if jid not in seen:
                arrivals[jid] = (arrival_t, float(job.meta["due_date"]), tuple(
                    tuple(float(v) for v in op.time_row) for op in job.operations
                ))
                seen.add(jid)
        if conditional:
            release = should_release_slack_threshold(
                len(env.orch.buffer), env._get_buffer_stats(arrival_t)["min_slack"],
                0.0, arrival_t, env.orch._last_full_rows, env.orch.M,
            )
            action = names.index("PPO" if release else "HOLD")
        elif cadence is None:
            action, _ = policy_action(api, model, env._observe(), device, env.get_action_mask())
        else:
            action = names.index("PPO") if (step + 1) % cadence == 0 else names.index("HOLD")
        actions[names[action]] += 1
        old_release_count = env.release_count
        if record_trace:
            trace_before = pre_event(arrival_t)
        _, _, done, truncated, info = env.step(action)
        if record_trace:
            trace.append(dict(
                Type="arrival", Arrival_Event=step + 1, Time=arrival_t,
                Action=names[info["executed_action"]], Due_Direction=None, Due_Job_ID=None,
                **trace_before, TD_After=info["actual_td"],
                SC_Total=env.release_stability_cost_total, SC_Added=info["release_stability_cost"],
                ASD=info["release_abs_start_time_deviation"], Flip=info["release_pair_flip_count"],
                Machine_Change=info["release_machine_change_count"],
            ))
        if env.release_count > old_release_count:
            releases.append(dict(
                Arrival_Event=step + 1, Time=arrival_t, Releases=env.release_count - old_release_count,
                ASD=info["release_abs_start_time_deviation"], Flip=info["release_pair_flip_count"],
                Machine_Change=info["release_machine_change_count"], SC=info["release_stability_cost"],
            ))
        assert done == (step + 1 == horizon) and not truncated
        if done:
            break

        while ci < len(changes) and changes[ci][0] < env.t_next:
            t, fixed_jid, sign, p, new_due = changes[ci]
            assert arrival_t < t
            if record_trace:
                trace_before = pre_event(t)
            finishes = complete_times(env.orch)
            buffered = {int(job.job_id) for job in env.orch.buffer}
            pool_size = None
            jid = fixed_jid
            if online_rng is not None:
                candidates = sorted(
                    i for i in arrivals
                    if i not in changed_jobs and env.all_job_due_dates[i] > t
                    and (include_buffer_targets if i in buffered else finishes.get(i, 0.0) > t)
                )
                pool_size = len(candidates)
                jid = int(online_rng.choice(candidates)) if candidates else None
            old_due = None if jid is None else float(env.all_job_due_dates[jid])
            c = finishes.get(jid)
            job_status = (
                "no_candidate" if jid is None else
                "buffer" if jid in buffered else
                "completed" if c is not None and c <= t else
                "scheduled_unfinished"
            )
            env.t_now = t
            env.orch.tick_without_release(t)
            if jid is not None:
                assert old_due is not None and t < old_due and jid not in changed_jobs
                if online_rng is not None:
                    new_due = old_due + sign * p * (old_due - t)
                env.all_job_due_dates[jid] = new_due
                for collection in (env.orch.buffer, env.orch._last_jobs_snapshot):
                    for job in collection:
                        if int(job.job_id) == jid:
                            job.meta["due_date"] = new_due
                changed_jobs.add(jid)
            else:
                new_due = None
            # The next arrival may be the terminal one; this change itself is not.
            if cadence is None and not conditional:
                env.event_horizon = horizon + 1
                try:
                    action, _ = policy_action(api, model, env._observe(), device, env.get_action_mask())
                finally:
                    env.event_horizon = horizon
            else:
                action = names.index("HOLD")
            method = lower_method_for_action(action)
            if method is not None:
                release_with_lower_method(env.orch, t, lower_method=method)
                env.release_count += 1
                env.agent_release_count += 1
                env._last_release_td = float(env.orch.get_total_tardiness_estimate(env.all_job_due_dates))
                env._last_release_mk = env._current_plan_makespan(t)
            c_after = complete_times(env.orch).get(jid)
            audits.append(dict(
                Event=ci + 1, Time=t, Job_ID=jid, Fixed_Job_ID=fixed_jid,
                Direction="advance" if sign < 0 else "delay",
                Applied=jid is not None, Candidate_Count=pool_size, Job_Status=job_status,
                Fraction=p, Old_Due=old_due, New_Due=new_due, Completion_Before=c,
                Already_Complete=c is not None and c <= t,
                Newly_Tardy=c is not None and new_due is not None and new_due < c <= old_due,
                Action=names[action], Completion_After=c_after,
            ))
            if record_trace:
                trace.append(dict(
                    Type="due_change", Arrival_Event=step + 1, Time=t, Action=names[action],
                    Due_Direction=audits[-1]["Direction"], Due_Job_ID=jid, **trace_before,
                    TD_After=env.orch.get_total_tardiness_estimate(env.all_job_due_dates),
                    SC_Total=env.release_stability_cost_total, SC_Added=0.0,
                    ASD=0.0, Flip=0, Machine_Change=0,
                ))
            ci += 1
        advance_arrival()

    assert ci == len(changes)
    fins = complete_times(env.orch)
    due = dict(env.all_job_due_dates)
    assert set(fins) == set(due) and not env.orch.buffer
    final = env.orch.get_final_kpi_stats(due)
    assert abs(final["tardiness"] - td(fins, due)) < 1e-7
    env.close()
    return dict(
        arrivals=arrivals, finishes=fins, due=due, final=final, actions=actions, audits=audits,
        releases=releases, trace=trace, stability=dict(
            SC=env.release_stability_cost_total, ASD=env.release_abs_start_time_deviation,
            Flip=env.release_pair_flip_count, Machine_Change=env.release_machine_change_count,
        ),
    )


def td(finishes, due):
    return sum(max(0.0, c - due[i]) for i, c in finishes.items())


def run_online_pool(api, model, device, args, scenarios):
    reference = {
        row["Scenario"]: row for row in read_csv(args.online_pool_from / "summary.csv")
        if int(row["Seed"]) == args.seed
    }
    summaries = []
    for scenario in args.scenario or scenarios:
        old = reference[scenario]
        events = read_csv(args.online_pool_from / f"{scenario}_change_events.csv")
        changes = [
            (float(x["Time"]), int(x["Job_ID"]), -1 if x["Direction"] == "advance" else 1,
             float(x["Fraction"]), float(x["New_Due"]))
            for x in events
        ]
        assert sorted(changes) == changes and len(changes) == 40
        print(f"[RUN] {scenario} 40 online-pool events", flush=True)
        result = rollout(
            api, model, device, scenario, args.seed, changes,
            online_rng=api["np"].random.default_rng([args.seed, scenarios.index(scenario), 1931]),
        )
        assert len(result["arrivals"]) == int(old["New_Jobs"])
        assert all(
            abs(result["arrivals"][int(x["Job_ID"])][1] - float(x["Old_Due"])) < 1e-8
            and result["arrivals"][int(x["Job_ID"])][0] <= float(x["Time"])
            for x in events
        ), "Reference event jobs do not match the regenerated instance"
        audits = result["audits"]
        assert [(a["Time"], a["Direction"], a["Fraction"]) for a in audits] == [
            (float(x["Time"]), x["Direction"], float(x["Fraction"])) for x in events
        ]
        assert len({a["Job_ID"] for a in audits if a["Applied"]}) == sum(a["Applied"] for a in audits)
        assert not any(a["Already_Complete"] for a in audits)
        before = float(old["TD_No_Change"])
        fixed = float(old["TD_With_Change"])
        online = result["final"]["tardiness"]
        row = dict(
            Scenario=scenario, Seed=args.seed, New_Jobs=len(result["arrivals"]),
            TD_No_Change=before, TD_Fixed_Job=fixed, TD_Online_Pool=online,
            Delta_vs_No_Change=online-before, Delta_vs_Fixed_Job=online-fixed,
            MK_Online_Pool=result["final"]["makespan"],
            Scheduled_Change_Events=len(audits), Applied=sum(a["Applied"] for a in audits),
            No_Candidate=sum(not a["Applied"] for a in audits),
            Buffer=sum(a["Job_Status"] == "buffer" for a in audits),
            Scheduled_Unfinished=sum(a["Job_Status"] == "scheduled_unfinished" for a in audits),
            Advance_Newly_Tardy=sum(a["Newly_Tardy"] for a in audits),
            Change_HOLD=sum(a["Action"] == "HOLD" for a in audits),
            Change_PPO=sum(a["Action"] == "PPO" for a in audits),
            Change_Greedy=sum(a["Action"] == "Greedy" for a in audits),
        )
        print("[RESULT] " + json.dumps(row), flush=True)
        summaries.append(row)
        write_csv(args.output_dir / f"{scenario}_change_events.csv", audits)
        write_csv(args.output_dir / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--online-pool-from", type=Path, help="Reuse the fixed-job pilot's event times and comparisons")
    parser.add_argument("--scenario", action="append", choices=("baseline", "urgent", "burst_cluster"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params  # Load the explicit device before the shared helper initializes the project.

    api = import_project(args.config)
    api["torch"].set_num_threads(1)
    device = api["torch"].device(args.device)
    if device.type == "cuda":
        api["configs"].device = args.device
    model = make_model(api, args.weights, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries = []
    scenarios = ("baseline", "urgent", "burst_cluster")
    if args.online_pool_from is not None:
        run_online_pool(api, model, device, args, scenarios)
        return
    for scenario in args.scenario or scenarios:
        print(f"[RUN] {scenario} no change", flush=True)
        original = rollout(api, model, device, scenario, args.seed, [])
        events = make_changes(original["arrivals"], api["np"].random.default_rng(
            [args.seed, scenarios.index(scenario), 481]), 40)
        assert sum(sign < 0 for _, _, sign, _, _ in events) == 20
        print(f"[RUN] {scenario} 40 changes; no-change TD={original['final']['tardiness']:.4f}", flush=True)
        revised = rollout(api, model, device, scenario, args.seed, events)
        assert original["arrivals"] == revised["arrivals"], "Arrivals or original due dates diverged"
        assert {i: d for i, d in revised["due"].items() if d != original["due"][i]} == {
            i: d for _, i, _, _, d in events
        }
        before, after = original["final"]["tardiness"], revised["final"]["tardiness"]
        row = dict(
            Scenario=scenario, Seed=args.seed, New_Jobs=len(original["arrivals"]),
            TD_No_Change=before, TD_With_Change=after, Delta_TD=after-before,
            TD_Original_Schedule_New_Dates=td(original["finishes"], revised["due"]),
            TD_New_Schedule_Original_Dates=td(revised["finishes"], original["due"]),
            MK_No_Change=original["final"]["makespan"], MK_With_Change=revised["final"]["makespan"],
            Already_Complete=sum(x["Already_Complete"] for x in revised["audits"]),
            Advance_Newly_Tardy=sum(x["Newly_Tardy"] for x in revised["audits"]),
            Change_HOLD=sum(x["Action"] == "HOLD" for x in revised["audits"]),
            Change_PPO=sum(x["Action"] == "PPO" for x in revised["audits"]),
            Change_Greedy=sum(x["Action"] == "Greedy" for x in revised["audits"]),
        )
        print("[RESULT] " + json.dumps(row), flush=True)
        summaries.append(row)
        write_csv(args.output_dir / f"{scenario}_change_events.csv", revised["audits"])
        write_csv(args.output_dir / "summary.csv", summaries)


if __name__ == "__main__":
    main()
