"""Read-only diagnosis of paired state32/Slack logs; no scheduling is rerun."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019"
OUT = SOURCE / "performance_diagnosis"


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row, key):
    return float(row[key])


def only(directory, suffix):
    matches = list(Path(directory).glob("*" + suffix))
    assert len(matches) == 1, (directory, suffix)
    return matches[0]


def analyze(result):
    scenario, seed, method = result["Scenario"], int(result["Seed"]), result["Method_Key"]
    context = dict(Scenario=scenario, Seed=seed, Method=method)
    directory = Path(result["Output_Dir"])
    records = read(only(directory, "_ppo_release_log.csv"))
    initial = next(r for r in records if r["Record_Type"] == "INIT")
    end = next(r for r in records if r["Record_Type"] == "END")
    steps = [r for r in records if r["Record_Type"] == "STEP"]
    raw = {int(r["Event_ID"]): r for r in read(only(directory, "_raw_state.csv"))
           if r["Event_ID"].isdigit()}
    jobs = [r for r in read(only(directory, "_env_jobs.csv")) if r["phase"] == "arrival"]
    arrivals = defaultdict(list)
    for job in jobs:
        arrivals[int(job["event_id"]) + 1].append(job)
    audits = read(result["Selection_Audit_Path"]) if method == "state32" else []
    audit_index, pending, job_records, event_records = 0, {}, [], []
    prior_mk, prior_td = number(initial, "Makespan"), number(initial, "Total_Tardiness")

    def release(ids, time, event, action):
        for jid in ids:
            job = pending.pop(jid)
            due, arrival = number(job, "due_date"), number(job, "arrive_time")
            work, min_work = number(job, "total_proc_time_mean"), number(job, "min_total_proc_time")
            factor = 1.0 + (len(arrivals[int(job["event_id"]) + 1]) - 1) / 4 if scenario == "burst_cluster" else 1.0
            k = number(job, "k_value") / factor
            assert 1.5 <= k <= 3.0 or 8.0 <= k <= 12.0, k
            job_records.append({**context, "Job_ID": jid, "Urgent": int(k <= 3),
                                "Arrival_Event": int(job["event_id"]) + 1,
                                "Release_Event": event, "Release_Method": action,
                                "Arrival_Time": arrival, "Due": due, "Work": work,
                                "Min_Work": min_work, "Release_Time": time,
                                "Wait": time - arrival, "Wait_Events": event - int(job["event_id"]) - 1,
                                "Slack_At_Release": due - time - work,
                                "Optimistic_TD_Lower_Bound_At_Release": max(0., time + min_work - due),
                                "Already_Past_Due_At_Release": int(time > due)})

    for step in steps:
        event, time = int(step["Event_ID"]), number(step, "Time")
        pending.update({int(job["job_id"]): job for job in arrivals[event]})
        assert len(pending) == int(step["Buffer_Jobs_Before"])
        slacks = [number(j, "due_date") - time - number(j, "total_proc_time_mean") for j in pending.values()]
        assert math.isclose(min(slacks), number(step, "Buffer_Min_Slack"), abs_tol=2e-5)
        neg_count = sum(s < 0 for s in slacks)
        negative_pending = sum(max(0., -s) for s in slacks)
        past_due = sum(time > number(j, "due_date") for j in pending.values())
        executed = int(step["Action_Executed"])
        action = {0: "HOLD", 1: "PPO", 2: "Greedy"}[executed]
        selected_ids = []
        if action == "Greedy":
            audit = audits[audit_index]
            audit_index += 1
            assert math.isclose(number(audit, "Time"), time, abs_tol=1e-5)
            selected_ids = json.loads(audit["Selected_Job_IDs"])
            ranked = sorted(pending, key=lambda jid: number(pending[jid], "due_date") - time
                            - number(pending[jid], "total_proc_time_mean"))
            assert selected_ids == ranked[:1]
        elif action == "PPO":
            selected_ids = list(pending)
        release(selected_ids, time, event, action)
        terminal_flush_jobs = len(pending) if event == 160 else 0
        if terminal_flush_jobs:
            # Native terminal flush happens at the next sampled time, logged in END.
            release(list(pending), number(end, "Time"), event + 1, "Terminal_Flush")
        assert len(pending) == int(step["Buffer_Jobs_After"])
        before_mk = max(prior_mk, time)
        # Raw load stores the before-action plan tail, independent of current action.
        assert math.isclose(before_mk, time + number(raw[event], "Raw_Max_Load"), abs_tol=2e-5)
        assert math.isclose(prior_td, number(step, "TD_Before"), abs_tol=2e-5)
        td_after, mk_after = number(step, "TD_After"), number(step, "Makespan")
        event_records.append({**context, "Event": event, "Time": time,
                              "Action": action, "Requested": int(step["Action_Requested"]),
                              "Selected_Jobs": len(selected_ids), "Selected_IDs": json.dumps(selected_ids),
                              "Terminal_Flush_Jobs": terminal_flush_jobs,
                              "Buffer_Before": int(step["Buffer_Jobs_Before"]), "Buffer_After": len(pending),
                              "Buffer_Negative_Count": neg_count, "Buffer_Past_Due_Count": past_due,
                              "Buffer_Negative_Slack_Sum": negative_pending,
                              "Min_Slack": min(slacks),
                              "MK_Before": before_mk, "MK_After": mk_after,
                              "MK_Action_Delta": mk_after - before_mk,
                              "MK_Elapsed_Drift": before_mk - prior_mk,
                              "TD_Before": prior_td, "TD_After": td_after,
                              "TD_Action_Delta": td_after - prior_td,
                              "SC_Action": number(step, "Stability_Cost"),
                              "WIP_OP": int(step["WIP_OP_Count"]),
                              "Min_Machine_Tail_Gap": number(raw[event], "Raw_Min_Load"),
                              "Max_Machine_Tail_Gap": number(raw[event], "Raw_Max_Load")})
        prior_mk, prior_td = mk_after, td_after
    assert not pending and audit_index == len(audits)
    assert len(job_records) == len(jobs)
    assert math.isclose(prior_td, number(result, "Tardiness"), abs_tol=2e-5)
    assert math.isclose(prior_mk, number(result, "Makespan"), abs_tol=2e-5)
    assert math.isclose(number(initial, "Makespan")
                        + sum(e["MK_Action_Delta"] + e["MK_Elapsed_Drift"] for e in event_records),
                        prior_mk, abs_tol=2e-5)
    return job_records, event_records


def main():
    OUT.mkdir(exist_ok=True)
    results = [r for r in read(SOURCE / "all_seed_results.csv") if r["Method_Key"] in ("state32", "slack0")]
    inputs = {SOURCE / "all_seed_results.csv"}
    for result in results:
        inputs.update(Path(result["Output_Dir"]).glob("*.csv"))
        if result["Selection_Audit_Path"]:
            inputs.add(Path(result["Selection_Audit_Path"]))
        environment = only(result["Output_Dir"], "_env_jobs.csv")
        assert hashlib.sha256(environment.read_bytes()).hexdigest() == result["Environment_SHA256"]
    fingerprints = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    jobs, events = [], []
    for result in results:
        j, e = analyze(result)
        jobs.extend(j)
        events.extend(e)
    write("job_first_release.csv", jobs)
    write("event_diagnostics.csv", events)
    groups = defaultdict(list)
    for row in events:
        groups[row["Scenario"], row["Method"]].append(row)
    summary, actions = [], []
    for (scenario, method), group in groups.items():
        j = [r for r in jobs if (r["Scenario"], r["Method"]) == (scenario, method)]
        summary.append({"Scenario": scenario, "Method": method,
                        "Buffer_Before_Mean": fmean(r["Buffer_Before"] for r in group),
                        "Buffer_Before_Max": max(r["Buffer_Before"] for r in group),
                        "Negative_Buffer_Event_Pct": 100 * fmean(r["Buffer_Negative_Count"] > 0 for r in group),
                        "Negative_Buffer_Jobs_Mean": fmean(r["Buffer_Negative_Count"] for r in group),
                        "Past_Due_Buffer_Event_Pct": 100 * fmean(r["Buffer_Past_Due_Count"] > 0 for r in group),
                        "Wait_Mean": fmean(r["Wait"] for r in j),
                        "Urgent_Wait_Mean": fmean(r["Wait"] for r in j if r["Urgent"]),
                        "Normal_Wait_Mean": fmean(r["Wait"] for r in j if not r["Urgent"]),
                        "Release_Negative_Slack_Pct": 100 * fmean(r["Slack_At_Release"] < 0 for r in j),
                        "Release_Already_Past_Due_Count_Per_Run": sum(r["Already_Past_Due_At_Release"] for r in j) / 5,
                        "Release_Optimistic_TD_LB_Per_Run": sum(r["Optimistic_TD_Lower_Bound_At_Release"] for r in j) / 5,
                        "Terminal_Flush_Jobs_Per_Run": sum(r["Terminal_Flush_Jobs"] for r in group) / 5,
                        "No_Future_Machine_Work_Event_Pct": 100 * fmean(r["Min_Machine_Tail_Gap"] < 1e-5 for r in group)})
        for action in ("HOLD", "PPO", "Greedy"):
            a = [r for r in group if r["Action"] == action and r["Event"] < 160]
            if not a:
                continue
            actions.append({"Scenario": scenario, "Method": method, "Action": action,
                            "Events_Nonterminal": len(a),
                            "TD_Signed_Change_Per_Run": sum(r["TD_Action_Delta"] for r in a) / 5,
                            "TD_Positive_Change_Per_Run": sum(max(0., r["TD_Action_Delta"]) for r in a) / 5,
                            "TD_Negative_Change_Per_Run": sum(min(0., r["TD_Action_Delta"]) for r in a) / 5,
                            "MK_Signed_Change_Per_Run": sum(r["MK_Action_Delta"] for r in a) / 5,
                            "MK_Positive_Change_Per_Run": sum(max(0., r["MK_Action_Delta"]) for r in a) / 5,
                            "MK_Negative_Change_Per_Run": sum(min(0., r["MK_Action_Delta"]) for r in a) / 5,
                            "Buffer_Mean": fmean(r["Buffer_Before"] for r in a),
                            "Min_Slack_Mean": fmean(r["Min_Slack"] for r in a),
                            "Negative_Buffer_Event_Pct": 100 * fmean(r["Buffer_Negative_Count"] > 0 for r in a),
                            "No_Future_Machine_Work_Event_Pct": 100 * fmean(r["Min_Machine_Tail_Gap"] < 1e-5 for r in a)})
    write("scenario_diagnostics.csv", summary)
    write("action_diagnostics.csv", actions)
    for row in summary + actions:
        print(json.dumps(row, ensure_ascii=True))
    paired = []
    by_event = {(r["Scenario"], r["Seed"], r["Method"], r["Event"]): r for r in events}
    for r in events:
        if r["Method"] != "state32":
            continue
        s = by_event[r["Scenario"], r["Seed"], "slack0", r["Event"]]
        paired.append({**r, "Slack_Action": s["Action"], "Slack_MK": s["MK_After"],
                       "Slack_TD": s["TD_After"], "Slack_Buffer": s["Buffer_After"],
                       "MK_Gap": r["MK_After"] - s["MK_After"],
                       "TD_Gap": r["TD_After"] - s["TD_After"]})
    write("paired_events.csv", paired)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in fingerprints.items())
    print("VERIFIED", len(results), "runs", len(events), "events", len(jobs), "job releases")


if __name__ == "__main__":
    main()
