"""Recover pre-PPO observations by replaying the recorded State44 decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isclose
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import compare_hl_due_date_smoke as comparison
from evaluate_hl_due_date import capture_event_trace


def parse_case(case):
    scenario, seed = case.rsplit(":", 1)
    if scenario not in comparison.SCENARIOS:
        raise argparse.ArgumentTypeError(f"Unknown scenario: {scenario}")
    return scenario, int(seed)


def planned_td_by_job(orch, due):
    finish = {}
    for row in orch._last_full_rows:
        job_id = int(row["job"])
        finish[job_id] = max(finish.get(job_id, 0.0), float(row["end"]))
    return {job_id: max(0.0, end - due[job_id]) for job_id, end in finish.items()}


def capture_before(env, obs, arrival, previous_ppo):
    orch, now = env.orch, env.t_now
    wip = orch.get_wip_job_stats(now)
    b = env._get_buffer_stats(now)
    tail = orch.get_buffer_tail_slack_stats(now)
    future = [r for r in orch._last_full_rows if float(r["start"]) >= now and float(r["end"]) > now]
    avg_op = mean(float(r["end"]) - float(r["start"]) for r in future) if future else 0.0
    optimistic = wip["wip_optimistic_negative_slack_sum"]
    planned = wip["wip_job_planned_td"]
    return dict(
        Time_Scale=env.time_scale, Before_MK=env._current_plan_makespan(now),
        Buffer_Jobs=len(orch.buffer), Buffer_Min_Slack=b["min_slack"],
        Buffer_Total_Work=b["total_work"], Tail_Negative_Jobs=tail["negative_slack_count"],
        Tail_Negative_Sum=tail["negative_slack_sum"], WIP_Jobs=wip["wip_job_count"],
        WIP_Ops=wip["wip_op_count"], WIP_Work=wip["wip_total_remaining_work"],
        WIP_Planned_TD=planned, WIP_Unavoidable_TD=optimistic,
        WIP_Recoverable_TD=max(0.0, planned - optimistic),
        WIP_Recoverable_TD_Scaled=max(0.0, planned - optimistic) / env.time_scale,
        Near_Start_Ops=sum(float(r["start"]) < now + avg_op for r in future),
        Near_Start_Op_Fraction=sum(float(r["start"]) < now + avg_op for r in future) / max(1, len(future)),
        Arrivals_Since_PPO=arrival - previous_ppo,
        **{f"Obs_{i:02d}": float(value) for i, value in enumerate(obs)},
    )


def replay_case(case, source):
    from hl_gate_env import get_hl_action_names

    scenario, seed = case
    api, _, _ = comparison._WORKER
    cfg = api["configs"]
    names = get_hl_action_names(cfg)
    env = comparison.make_env(api, decision_interval=1)
    env.scenario_override = scenario
    observed = capture_event_trace(env, names, api["compute_composite_objective"])
    original = comparison.read_csv(source / f"{scenario}_seed{seed}_hrl_trace.csv")
    candidates = [
        i for i, old in enumerate(original) if old["Is_Arrival"] == "True"
        and int(old["Arrival_Event"]) < int(cfg.event_horizon)
        and old["Requested_Action"] == old["Action"] == "PPO"
    ]
    results = []
    previous_ppo = 0
    recorded_execute = env._execute_mixed_event
    sample = False
    td_after = {}

    def record_after(action):
        nonlocal td_after
        result = recorded_execute(action)
        if sample:
            td_after = planned_td_by_job(env.orch, env.all_job_due_dates)
        return result

    env._execute_mixed_event = record_after
    try:
        obs, info = env.reset(seed=seed)
        if obs.shape != (44,):
            raise ValueError("This inspection expects the State44 configuration")
        for i, old in enumerate(original[:max(candidates, default=-1) + 1]):
            action = names.index(old["Requested_Action"])
            if not info["action_mask"][action]:
                raise RuntimeError(f"Recorded action is masked at {case} event {i + 1}")
            sample = i in candidates
            if sample:
                arrival = int(old["Arrival_Event"])
                fields = capture_before(env, obs, arrival, previous_ppo)
                td_before = planned_td_by_job(env.orch, env.all_job_due_dates)
                buffer_ids = {int(job.job_id) for job in env.orch.buffer}
            obs, _, _, truncated, info = env.step(action)
            if truncated or len(observed) != i + 1:
                raise RuntimeError(f"Expected one step per recorded decision: {case} event {i + 1}")
            actual = observed[-1]
            if (any(str(actual[k]) != old[k] for k in ("Action", "Due_Event_IDs", "Due_Job_IDs"))
                    or any(not isclose(float(actual[k]), float(old[k]), rel_tol=1e-9, abs_tol=1e-7)
                           for k in ("Time", "TD_Before_Action", "MK", "TD", "SC", "OBJ"))):
                raise RuntimeError(f"Original trace did not reproduce: {case} event {i + 1}")
            if sample:
                old_delta = sum(td_after.get(j, t) - t for j, t in td_before.items())
                new_td = sum(td_after.get(j, 0.0) for j in buffer_ids)
                dm = actual["MK"] - fields["Before_MK"]
                dt = actual["TD"] - actual["TD_Before_Action"]
                ds = actual["SC_Added"]
                if not isclose(dt, old_delta + new_td, rel_tol=1e-9, abs_tol=1e-7):
                    raise RuntimeError(f"TD decomposition did not reconcile: {case} event {i + 1}")
                results.append(dict(
                    Scenario=scenario, Seed=seed, Arrival=arrival, Event=i + 1,
                    Before_TD=actual["TD_Before_Action"], Delta_MK=dm, Delta_TD=dt, SC_Added=ds,
                    Delta_OBJ=0.25 * (dm + dt) + 0.5 * ds, Old_Job_Delta_TD=old_delta, New_Job_TD=new_td,
                    **fields,
                ))
            if actual["Action"] == "PPO" and actual["Releases"] > 0:
                previous_ppo = actual["Arrival_Event"]
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=parse_case, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if not args.workers > 0 or len(set(args.cases)) != len(args.cases):
        parser.error("Use positive workers and unique cases")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(args.cases)), mp_context=get_context("spawn"),
        initializer=comparison.initialize_worker, initargs=(args.config, "cuda", None, True),
    ) as pool:
        futures = {pool.submit(replay_case, case, args.source): case for case in args.cases}
        for future in as_completed(futures):
            case = futures[future]
            results[case] = future.result()
            print(f"[{len(results)}/{len(args.cases)}] {case}: {len(results[case])} PPO states", flush=True)
    comparison.write_csv(args.output_dir / "ppo_states.csv",
                         [row for case in args.cases for row in results[case]])


if __name__ == "__main__":
    main()
