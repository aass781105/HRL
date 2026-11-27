"""Follow each policy's own harmed jobs forward on its unmodified trajectory."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isclose
from multiprocessing import get_context
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import compare_hl_due_date_smoke as sim
from evaluate_due_date_action_probe import verify_prefix
from evaluate_hl_due_date import scheduled_finishes

OLD = HERE.parent / "HLPPO-State44-L098-Handoff-20261126/test_8to12_best_val_20261126_111830"
CHECKPOINTS = {
    "State45_last": (HERE / "last", "State45", "last"),
    "State44_best": (OLD, "State44", "best_val"),
}
MIN_DAMAGE = 100.0
EPS = 1e-7


def recovered_amount(finishes, jobs):
    """Outstanding portion of this Greedy event's damage, with its due dates frozen."""
    td = debt = 0.0
    for job, (due, base, harm) in jobs.items():
        tardiness = max(0.0, finishes[job] - due)
        td += tardiness
        debt += min(harm, max(0.0, tardiness - base))
    return td, debt


def harm_events(trace):
    return {int(r["Event"]): r for r in trace if r["Action"] == "Greedy" and r["Terminal"] == "False"
            and int(r["Releases"]) and float(r["WIP_Greedy_TD_Delta"] or 0) >= MIN_DAMAGE}


def scan_case(folder, expected):
    scenario, seed = expected["Scenario"], int(expected["Seed"])
    original = sim.read_csv(folder / f"{scenario}_seed{seed}_hrl_trace.csv")
    selected = harm_events(original)
    cases, active, trajectory = [], [], []
    event = 0
    capture = sim.capture_event_trace

    def instrument(env, names, objective, **kwargs):
        rows = capture(env, names, objective, **kwargs)
        execute = env._execute_mixed_event

        def record(action):
            nonlocal event
            event += 1
            now = float(env.t_now)
            before = scheduled_finishes(env.orch._last_full_rows) if selected.get(event) or active else {}
            if event in selected:
                flex = {int(r["job"]) for r in env.orch._last_full_rows if float(r["start"]) > now}
                due_dates = {job: float(env.all_job_due_dates[job]) for job in flex}
            reward, info, done = execute(action)
            row = rows[-1]
            if not active and event not in selected:
                return reward, info, done
            after = scheduled_finishes(env.orch._last_full_rows)
            act = row["Action"]
            if act == "PPO" and not row["Actor_Decision"] or act == "PPO" and row["Requested_Action"] != "PPO":
                act = "Forced_PPO"
            for probe in active[:]:
                jobs = probe["jobs"]
                for finishes in (before, after):
                    for job in jobs.keys() - finishes.keys():
                        saved = probe["last_finishes"][job]
                        if saved > now + EPS:
                            raise RuntimeError(f"Unfinished tracked job disappeared: {scenario}/{seed}/e{event}: {job}")
                        finishes[job] = saved
                td_before, debt_before = recovered_amount(before, jobs)
                td_after, debt_after = recovered_amount(after, jobs)
                probe["last_finishes"] = {j: after[j] for j in jobs}
                delay = event - probe["Greedy_Event"]
                entry = dict(Scenario=scenario, Seed=seed, Greedy_Event=probe["Greedy_Event"], Event=event,
                             Time=now, Event_Delay=delay, Action=act, Due_Event_IDs=row["Due_Event_IDs"],
                             Cohort_TD_Before=td_before, Cohort_TD_After=td_after,
                             Greedy_Debt_Before=debt_before, Greedy_Debt_After=debt_after,
                             TD_All_Before=row["TD_Before_Action"], TD_All_After=row["TD"],
                             SC_Added=row["SC_Added"], Projected_OBJ_After=row["OBJ"])
                trajectory.append(entry)
                if act == "PPO":
                    if not probe["First_PPO_Event"]:
                        probe.update(First_PPO_Event=event, First_PPO_Delay=delay)
                    if td_after < td_before - EPS and not probe["First_PPO_TD_Reduction_Event"]:
                        probe.update(First_PPO_TD_Reduction_Event=event)
                    if debt_after < debt_before - EPS:
                        if not probe["First_PPO_Recovery_Event"]:
                            probe.update(First_PPO_Recovery_Event=event, First_PPO_Recovery_Delay=delay,
                                         First_PPO_Recovery_Time=now-probe["Greedy_Time"],
                                         First_PPO_Recovery_TD_Before=td_before, First_PPO_Recovery_TD_After=td_after,
                                         First_PPO_Recovery_SC_Added=row["SC_Added"])
                        if debt_before-debt_after > probe["Max_PPO_Recovery_At_One_Event"]:
                            probe["Max_PPO_Recovery_At_One_Event"] = debt_before-debt_after
                if debt_after <= EPS:
                    probe.update(First_Full_Recovery_Event=event, First_Full_Recovery_Delay=delay,
                                 First_Full_Recovery_Action=act)
                    active.remove(probe)
                elif done or all(after[j] <= now + EPS for j in jobs):
                    active.remove(probe)
                probe["Debt_When_Tracking_Ended"] = debt_after
            if event in selected:
                jobs = {}
                for job, due in due_dates.items():
                    base = max(0.0, before[job] - due)
                    harm = max(0.0, after[job] - due) - base
                    if harm > EPS:
                        jobs[job] = (due, base, harm)
                observed = float(row["WIP_Greedy_TD_Delta"])
                if not isclose(float(selected[event]["WIP_Greedy_TD_Delta"]), observed, abs_tol=EPS) or not jobs:
                    raise RuntimeError(f"Greedy damage did not reproduce: {scenario}/{seed}/e{event}")
                positive_td = sum(j[2] for j in jobs.values())
                probe = dict(
                    Scenario=scenario, Seed=seed, Greedy_Event=event, Greedy_Time=now,
                    WIP_Net_TD_Damage=observed, Harmed_Job_TD_Damage=positive_td, Harmed_Job_Count=len(jobs),
                    Harmed_Job_IDs=";".join(map(str, sorted(jobs))), First_PPO_Event="", First_PPO_Delay="",
                    First_PPO_TD_Reduction_Event="", First_PPO_Recovery_Event="", First_PPO_Recovery_Delay="",
                    First_PPO_Recovery_Time="", First_PPO_Recovery_TD_Before="", First_PPO_Recovery_TD_After="",
                    First_PPO_Recovery_SC_Added="", Max_PPO_Recovery_At_One_Event=0.0,
                    First_Full_Recovery_Event="", First_Full_Recovery_Delay="", First_Full_Recovery_Action="",
                    Debt_When_Tracking_Ended=positive_td, Native_Final_OBJ=expected["OBJ"],
                    jobs=jobs, last_finishes={j: after[j] for j in jobs},
                )
                cases.append(probe)
                active.append(probe)
            return reward, info, done

        env._execute_mixed_event = record
        return rows

    sim.capture_event_trace = instrument
    try:
        result, trace, _, schedule = sim.run_case(*sim._WORKER, scenario, seed, "hrl", greedy_diagnostics=True)
    finally:
        sim.capture_event_trace = capture
    if (len(trace) != len(original) or len(cases) != len(selected)
            or schedule != sim.read_reference_schedule(folder, scenario, seed, "hrl")
            or trace[-1]["Action"] != original[-1]["Action"]
            or any(not isclose(result[k], float(expected[k]), rel_tol=1e-9, abs_tol=EPS)
                   for k in ("MK", "TD", "SC", "OBJ"))):
        raise RuntimeError(f"Native trajectory did not reproduce: {scenario}/{seed}")
    verify_prefix(trace, original, len(trace)-1)
    for probe in cases:
        del probe["jobs"], probe["last_finishes"]
    return cases, trajectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=CHECKPOINTS)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    name = args.checkpoint
    folder, model, ckpt = CHECKPOINTS[name]
    config = ROOT / f"yaml_config/HLPPO_DueChange_8to12_{model}_g1_l098.yml"
    weights = ROOT / f"trained_weights/high_level/HLPPO_DueChange_8to12_{model}_g1_l098_{ckpt}.pth"
    output = HERE / "native_greedy_recovery" / name
    output.mkdir(parents=True, exist_ok=True)
    queue = []
    aggregates = defaultdict(lambda: [0, 0])
    for row in sim.read_csv(folder / "comparison.csv"):
        trace = sim.read_csv(folder / f"{row['Scenario']}_seed{row['Seed']}_hrl_trace.csv")
        n = len(harm_events(trace))
        aggregates[row["Scenario"]][0] += sum(r["Action"] == "Greedy" and int(r["Releases"]) > 0
                                              and r["Terminal"] == "False" for r in trace)
        aggregates[row["Scenario"]][1] += n
        if n:
            queue.append(row)
    cases, trajectory = [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=sim.initialize_worker, initargs=(config, "cuda", weights, True)) as pool:
        futures = {pool.submit(scan_case, folder, row): row for row in queue}
        for idx, future in enumerate(as_completed(futures), 1):
            audit, steps = future.result()
            cases.extend(audit)
            trajectory.extend(steps)
            s = futures[future]
            print(f"{name} {idx}/{len(queue)}: {s['Scenario']} seed {s['Seed']}, {len(audit)} events", flush=True)
    cases.sort(key=lambda r: (r["Scenario"], r["Seed"], r["Greedy_Event"]))
    trajectory.sort(key=lambda r: (r["Scenario"], r["Seed"], r["Greedy_Event"], r["Event"]))
    assert len(cases) == sum(v[1] for v in aggregates.values())
    sim.write_csv(output / "harmful_events.csv", cases)
    sim.write_csv(output / "cohort_td_by_event.csv", trajectory)
    sim.write_csv(output / "coverage.csv", [dict(Scenario=k, Greedy_Releases=v[0], Harmful_Events=v[1]) for k,v in aggregates.items()])


if __name__ == "__main__":
    main()
