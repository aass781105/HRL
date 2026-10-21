"""Summarize validated single-event interventions without rerunning anything."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import read_csv, write_csv
from analysis.run_state32_counterfactual import ACTIONS, CASES, OUTPUT


def main():
    rows, summary = [], []
    for case in CASES:
        group = []
        for action in ACTIONS:
            path = OUTPUT / "completed" / f"{case}_{action}.json"
            if not path.exists():
                raise ValueError(f"Experiment incomplete: {case} {action}")
            group.append(json.loads(path.read_text(encoding="utf-8")))
        if len({r["Preaction_SHA256"] for r in group}) != 1:
            raise ValueError("Unmatched pre-action states")
        native = next(r for r in group if r["Action"] == r["Native_Action"])
        best = min(group, key=lambda r: r["OBJ"])
        native_boundary = json.loads((OUTPUT / "boundaries" / f"{case}_{native['Action']}.json").read_text(encoding="utf-8"))
        irreversible = sum(float(td) for jid, td in native_boundary["Before"]["TD_By_Job"].items()
                           if float(native_boundary["Before"]["Finish"][jid]) <= native_boundary["Before"]["Time"])
        for row in group:
            for metric in ("MK", "TD", "ASD", "Flip", "MCh", "SC", "OBJ"):
                row[f"Delta_{metric}_vs_Native"] = row[metric] - native[metric]
            row["Weighted_Delta_MK"] = .25 * row["Delta_MK_vs_Native"]
            row["Weighted_Delta_TD"] = .25 * row["Delta_TD_vs_Native"]
            row["Weighted_Delta_SC"] = .5 * row["Delta_SC_vs_Native"]
            assert abs(row["Delta_OBJ_vs_Native"] - sum(row[k] for k in
                       ("Weighted_Delta_MK", "Weighted_Delta_TD", "Weighted_Delta_SC"))) < 1e-6
        summary.append({"Case": case, "Scenario": native["Scenario"], "Seed": native["Seed"],
                        "Event": native["Event"], "Native_Action": native["Action"],
                        "Native_OBJ": native["OBJ"], "Slack_OBJ": native["Slack_OBJ"],
                        "Best_Action": best["Action"], "Best_OBJ": best["OBJ"],
                        "Best_Improvement": native["OBJ"] - best["OBJ"],
                        "Best_Gap_vs_Slack": best["OBJ_Gap_vs_Slack"],
                        "Completed_Job_TD_Before_Target": irreversible,
                        "Original_Loss_Reversed": int(native["OBJ_Gap_vs_Slack"] > 0 and best["OBJ_Gap_vs_Slack"] < 0),
                        "Greedy_Immediate_Old_Job_TD_Change": next(r["Old_Job_TD_Change"] for r in group if r["Action"] == "Greedy"),
                        "Greedy_Immediate_New_Job_TD": next(r["Released_Job_TD"] for r in group if r["Action"] == "Greedy")})
        rows.extend(group)
    write_csv(OUTPUT / "all_branch_results.csv", rows)
    write_csv(OUTPUT / "causal_summary.csv", summary)
    lines = ["# State32 one-event intervention results", "",
             "Each case replays the original HRL_MAIN prefix, changes only the target action,",
             "then uses the same trained policy on the changed states until event 160.",
             "All three branches have the same hashed pre-action state (including queues,",
             "observations, buffer jobs, machine tails and RNG states). Unmodified branches",
             "reproduce all 160 original event records except runtime. The complete generated",
             "job-stream CSV hash also matches. Slack results are cached, not rerun.", "",
             "SC=.001*ASD+.1*Flip+2*MCh; OBJ=.25*(MK+TD)+.5*SC.",
             "Greedy admits one minimum ordinary-slack job with relocation50x50.",
             "No YAML, production scheduler, checkpoint or training change; no plots.", "",
             "## Final outcomes", "",
             "|Case|Action|MK|TD|SC|OBJ|Delta OBJ vs native|Gap vs Slack|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        label = row["Action"] + (" (native)" if row["Action"] == row["Native_Action"] else "")
        lines.append(f"|{row['Case']}|{label}|{row['MK']:.2f}|{row['TD']:.2f}|{row['SC']:.2f}|"
                     f"{row['OBJ']:.2f}|{row['Delta_OBJ_vs_Native']:+.2f}|{row['OBJ_Gap_vs_Slack']:+.2f}|")
    lines.extend(["", "## Immediate Greedy TD decomposition", "",
                  "Old-job TD is the signed change for already scheduled jobs. New-job TD",
                  "is the tardiness assigned to the job admitted by this Greedy call.", "",
                  "|Case|Old-job TD change|New-job TD|",
                  "|---|---:|---:|"])
    for row in summary:
        lines.append(f"|{row['Case']}|{row['Greedy_Immediate_Old_Job_TD_Change']:.2f}|"
                     f"{row['Greedy_Immediate_New_Job_TD']:.2f}|")
    lines.extend(["", "## Scope", "",
                  "These are selected diagnostic cases from one trained checkpoint, not an",
                  "unbiased new policy benchmark or a proof that PPO should always be preferred.",
                  "Future actions can change because the original policy observes changed states;",
                  "only the target decision is forced. Immediate solver differences and final",
                  "closed-loop effects are reported separately. Improvements from different",
                  "case interventions cannot be summed, particularly when seeds overlap.", "",
                  "Files: causal_summary.csv, all_branch_results.csv, cases/, boundaries/",
                  "(pre/post schedules and per-job TD), jobs/ (immediate and final per-job KPIs),",
                  "runs/ (native HRL_MAIN CSVs), console/, manifest.json."])
    candidates = []
    for case in CASES:
        greedy = json.loads((OUTPUT / "boundaries" / f"{case}_Greedy.json").read_text(encoding="utf-8"))
        ids = greedy["After"]["Released_IDs"]
        assert len(ids) == 1
        jid = ids[0]
        for action in ACTIONS:
            boundary = json.loads((OUTPUT / "boundaries" / f"{case}_{action}.json").read_text(encoding="utf-8"))
            operations = sorted((r for r in boundary["After"]["Rows"] if int(r["job"]) == jid), key=lambda r: r["op"])
            final = next(r for r in read_csv(OUTPUT / "jobs" / f"{case}_{action}_final.csv") if int(r["Job_ID"]) == jid)
            candidates.append({"Case": case, "Action": action, "Greedy_Candidate_ID": jid,
                               "Decision_Time": boundary["Before"]["Time"], "Due": float(final["Due"]),
                               "Immediate_First_Start": operations[0]["start"] if operations else "",
                               "Immediate_Completion": operations[-1]["end"] if operations else "",
                               "Immediate_TD": max(0., operations[-1]["end"] - float(final["Due"])) if operations else "",
                               "Final_Completion": float(final["Finish"]), "Final_TD": float(final["TD"])})
    write_csv(OUTPUT / "candidate_job_outcomes.csv", candidates)
    lines.extend(["", "## Same candidate under different target actions", "",
                  "The candidate is the single job selected by Greedy at the common state.",
                  "A blank immediate result under HOLD means it remains unadmitted at that event.",
                  "Final results include all subsequent decisions by the original policy.", "",
                  "|Case|Action|Job|Due|Immediate first start|Immediate completion|Immediate TD|Final TD|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in candidates:
        render = lambda value: "" if value == "" else f"{float(value):.2f}"
        lines.append(f"|{r['Case']}|{r['Action']}|{r['Greedy_Candidate_ID']}|{r['Due']:.2f}|"
                     f"{render(r['Immediate_First_Start'])}|{render(r['Immediate_Completion'])}|"
                     f"{render(r['Immediate_TD'])}|{r['Final_TD']:.2f}|")
    lines.extend(["", "`jobs/*_final.csv` preserves zero-based native source `event_id` in",
                  "its Arrival_Event column (and phase=init marks initial jobs). Other",
                  "decision-event columns use the native one-based STEP event numbering."])
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for row in summary:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
