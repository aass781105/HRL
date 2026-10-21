"""Locate retrospective OBJ loss crossings from existing paired event logs."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019"
OUTPUT = SOURCE / "performance_diagnosis"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def objective(row):
    return .25 * (float(row["Makespan"]) + float(row["Total_Tardiness"])) + .5 * float(row["Stability_Cost_Total"])


def write(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    steps = read(SOURCE / "all_step_results.csv")
    lookup = {(r["Scenario"], int(r["Seed"]), r["Method_Key"], int(r["Event_ID"])): r
              for r in steps if r["Method_Key"] in ("state32", "slack0")}
    jobs = read(OUTPUT / "job_first_release.csv")
    selected = {(r["Scenario"], int(r["Seed"]), int(r["Release_Event"])): r
                for r in jobs if r["Method"] == "state32" and r["Release_Method"] == "Greedy"}
    crossings, largest = [], []
    for scenario in ("baseline", "urgent", "burst_cluster"):
        for seed in range(1, 6):
            gaps = {e: objective(lookup[scenario, seed, "state32", e])
                    - objective(lookup[scenario, seed, "slack0", e]) for e in range(1, 161)}
            if gaps[160] <= 0:
                continue
            crossing = next(e for e in range(1, 161) if all(gaps[n] > 0 for n in range(e, 161)))
            assert crossing > 1
            assert gaps[crossing - 1] <= 0 < gaps[crossing]

            def describe(event):
                h, s = (lookup[scenario, seed, m, event] for m in ("state32", "slack0"))
                hp, sp = (lookup[scenario, seed, m, event - 1] for m in ("state32", "slack0"))
                job = selected.get((scenario, seed, event))
                dmk = (float(h["Makespan"]) - float(hp["Makespan"])) - (float(s["Makespan"]) - float(sp["Makespan"]))
                dtd = (float(h["Total_Tardiness"]) - float(hp["Total_Tardiness"])) - (float(s["Total_Tardiness"]) - float(sp["Total_Tardiness"]))
                dsc = (float(h["Stability_Cost_Total"]) - float(hp["Stability_Cost_Total"])) - (float(s["Stability_Cost_Total"]) - float(sp["Stability_Cost_Total"]))
                increase = gaps[event] - gaps[event - 1]
                assert abs(.25 * dmk + .25 * dtd + .5 * dsc - increase) < 1e-6
                return {
                    "Scenario": scenario, "Seed": seed, "Event": event,
                    "Persistent_Loss_Crossing": crossing, "Is_Crossing": int(event == crossing),
                    "HRL_Action": h["Action_Str"], "Slack_Action": s["Action_Str"],
                    "Includes_Terminal_Cleanup": int(event == 160),
                    "OBJ_Gap_Before": gaps[event - 1], "OBJ_Gap_After": gaps[event],
                    "OBJ_Gap_Increase": increase, "Final_OBJ_Gap": gaps[160],
                    "Gap_Change_After_This_Event": gaps[160] - gaps[event],
                    "MK_Gap_Contribution": .25 * dmk,
                    "TD_Gap_Contribution": .25 * dtd,
                    "SC_Gap_Contribution": .5 * dsc,
                    "HRL_MK_Before": hp["Makespan"], "HRL_MK_After": h["Makespan"],
                    "HRL_TD_Before": hp["Total_Tardiness"], "HRL_TD_After": h["Total_Tardiness"],
                    "HRL_SC_Increment": float(h["Stability_Cost_Total"]) - float(hp["Stability_Cost_Total"]),
                    "Slack_MK_Before": sp["Makespan"], "Slack_MK_After": s["Makespan"],
                    "Slack_TD_Before": sp["Total_Tardiness"], "Slack_TD_After": s["Total_Tardiness"],
                    "Slack_SC_Increment": float(s["Stability_Cost_Total"]) - float(sp["Stability_Cost_Total"]),
                    "HRL_Buffer_Before": h["Buffer_Jobs_Before"], "HRL_Buffer_After": h["Buffer_Jobs_After"],
                    "Slack_Buffer_Before": s["Buffer_Jobs_Before"], "Slack_Buffer_After": s["Buffer_Jobs_After"],
                    "Greedy_Job_ID": job["Job_ID"] if job else "",
                    "Greedy_Job_Urgent": job["Urgent"] if job else "",
                    "Greedy_Job_Arrival_Event": job["Arrival_Event"] if job else "",
                    "Greedy_Job_Release_Slack": job["Slack_At_Release"] if job else "",
                }

            crossings.append(describe(crossing))
            for event in sorted(range(2, 161), key=lambda e: gaps[e] - gaps[e - 1], reverse=True)[:5]:
                largest.append(describe(event))
    write("persistent_obj_loss_crossings.csv", crossings)
    write("largest_obj_gap_increases.csv", largest)
    assert len(crossings) == 11
    assert sum(r["HRL_Action"] == "greedy_insertion" and not r["Includes_Terminal_Cleanup"] for r in crossings) == 9
    assert sum(r["Greedy_Job_Urgent"] == "1" for r in crossings if not r["Includes_Terminal_Cleanup"]) == 8
    print("Verified 11 persistent loss crossings and 55 largest gap-increase events.")
    for r in crossings:
        print(r["Scenario"], r["Seed"], r["Event"], r["HRL_Action"],
              round(r["OBJ_Gap_Before"], 2), round(r["OBJ_Gap_After"], 2), round(r["Final_OBJ_Gap"], 2))


if __name__ == "__main__":
    main()
