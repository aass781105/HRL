"""Copy the existing 15 paired Slack/PPO cases into a standalone collection."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    check_close, inspect_run, read_csv, sha256, unique_file, write_csv,
)
from analysis.run_state33_l1_200_vs_300 import save_json

SOURCE = ROOT / "analysis_results/tailcount300_3s5_20261023/all_seed_results.csv"
OUTPUT = ROOT / "analysis_results/slack0_3scenarios_5seeds"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS = (1, 2, 3, 4, 5)
METRICS = {
    "Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh",
    "Performance_Cost": "P", "Stability_Cost": "SC", "OBJ": "OBJ",
    "OBJ_Stability2": "OBJ_SCx2", "OBJ_Stability3": "OBJ_SCx3",
    "HOLD_Count": "HOLD", "PPO_Count": "PPO", "Greedy_Count": "Greedy",
    "Release_Count": "Releases", "Elapsed_Time_Sec": "Source_Runtime_s",
}


def load_slack_cases(source=SOURCE):
    rows = [r for r in read_csv(source) if r["Method_Key"] == "slack0"]
    expected = {(sc, seed) for sc in SCENARIOS for seed in SEEDS}
    actual = {(r["Scenario"], int(r["Seed"])) for r in rows}
    if len(rows) != 15 or actual != expected:
        raise ValueError("Expected exactly three scenarios and seeds 1-5")
    return sorted(rows, key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"])))


def verify_case(row):
    output = Path(row["Output_Dir"]).resolve()
    if not output.is_relative_to(ROOT / "analysis_results"):
        raise ValueError(f"Run lies outside workspace analysis_results: {output}")
    environment = unique_file(output, "_env_jobs.csv")
    if sha256(environment) != row["Environment_SHA256"]:
        raise ValueError(f"Instance hash mismatch: {output}")
    steps, requested, executed, _ = inspect_run(output, 160, "slack0")
    for action in ("HOLD", "PPO", "Greedy"):
        if requested[action] != int(row[f"{action}_Count"]):
            raise ValueError(f"Action count mismatch: {output}/{action}")
    if requested["Greedy"] or executed["Greedy"]:
        raise ValueError("Slack reference must never use Greedy")
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer is not empty")
    for metric, field in (("Abs_Start_Time_Deviation", "ASD"),
                          ("Pair_Flip_Count", "Flip"), ("Machine_Change_Count", "Machine_Change")):
        check_close(row[metric], sum(float(r[field]) for r in steps), metric)
    performance = .5 * (float(row["Makespan"]) + float(row["Tardiness"]))
    stability = (.001 * float(row["Abs_Start_Time_Deviation"])
                 + .1 * float(row["Pair_Flip_Count"]) + 2. * float(row["Machine_Change_Count"]))
    check_close(row["Performance_Cost"], performance, "P")
    check_close(row["Stability_Cost"], stability, "SC")
    check_close(row["OBJ"], .5 * (performance + stability), "OBJ")
    return steps


def summarize(rows):
    tables, numeric = [], []
    for scenario in (*SCENARIOS, "All"):
        group = [r for r in rows if scenario == "All" or r["Scenario"] == scenario]
        if len(group) != (15 if scenario == "All" else 5):
            raise ValueError(f"Incomplete summary group: {scenario}")
        table = {"Scenario": scenario, "Method_Key": "slack0", "Cases": len(group)}
        stats = dict(table)
        for key, label in METRICS.items():
            values = [float(r[key]) for r in group]
            mean, std = statistics.fmean(values), statistics.pstdev(values)
            table[label] = f"{mean:.2f}({std:.2f})"
            stats[key + "_Mean"], stats[key + "_Std"] = mean, std
        tables.append(table)
        numeric.append(stats)
    return tables, numeric


def consolidate(source=SOURCE, output=OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / "analysis_results"):
        raise ValueError("Output must remain inside workspace analysis_results")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing collection: {output}")
    source_hash = sha256(source)
    cases = load_slack_cases(source)
    inventory = []
    for row in cases:
        verify_case(row)
        run = Path(row["Output_Dir"])
        files = [(p, sha256(p)) for p in sorted(run.rglob("*")) if p.is_file()]
        if not files:
            raise ValueError(f"Missing source run files: {run}")
        inventory.append((row, run, files))

    output.mkdir(parents=True, exist_ok=False)
    copied, file_records, all_steps = [], [], []
    for original, run, files in inventory:
        destination = output / "runs" / original["Scenario"] / f"seed{int(original['Seed']):03d}"
        destination.mkdir(parents=True, exist_ok=False)
        for path, expected in files:
            target = destination / path.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if sha256(path) != expected or sha256(target) != expected:
                raise ValueError(f"Copy verification failed: {path}")
            file_records.append({"Source": str(path), "Copy": str(target), "SHA256": expected})
        row = {**original, "Output_Dir": str(destination),
               "Source_Output_Dir": str(run), "Consolidation_Source_CSV": str(source),
               "Result_Source": "copied_existing_no_rerun"}
        steps = verify_case(row)
        all_steps.extend({"Scenario": row["Scenario"], "Seed": int(row["Seed"]),
                          "Method_Key": "slack0", **step} for step in steps)
        copied.append(row)

    write_csv(output / "all_seed_results.csv", copied)
    tables, numeric = summarize(copied)
    write_csv(output / "comparison_table.csv", tables)
    write_csv(output / "summary_statistics.csv", numeric)
    per_seed = []
    for seed in SEEDS:
        group = [r for r in copied if int(r["Seed"]) == seed]
        per_seed.append({"Seed": seed, "Scenarios": len(group),
                         **{key: statistics.fmean(float(r[key]) for r in group) for key in METRICS}})
    write_csv(output / "per_seed_three_scenarios.csv", per_seed)
    fields = list(dict.fromkeys(key for row in all_steps for key in row))
    write_csv(output / "all_step_results.csv", [{k: row.get(k, "") for k in fields} for row in all_steps])
    for scenario in SCENARIOS:
        write_csv(output / "tables" / f"{scenario}.csv", [r for r in copied if r["Scenario"] == scenario])

    if sha256(source) != source_hash or any(sha256(r["Source"]) != r["SHA256"] for r in file_records):
        raise ValueError("Original source data changed during consolidation")
    if len(all_steps) != 2400:
        raise ValueError("Expected 15 cases x 160 STEP records")
    save_json(output / "manifest.json", {
        "Created_UTC": datetime.now(timezone.utc).isoformat(),
        "Source_Result_CSV": str(source), "Source_Result_SHA256": source_hash,
        "Scenarios": list(SCENARIOS), "Seeds": list(SEEDS), "Cases": 15,
        "Rule": "buffer nonempty and (ordinary minimum slack < 0 or any machine has no future work): full PPO; otherwise HOLD",
        "Objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
        "Action_Counts": "requested STEP actions before terminal overrides",
        "Standard_Deviation": "population, ddof=0",
        "Rerun": False, "Runtime_Values": "copied from historical runs; not consolidation time",
        "Copied_Files": file_records,
    })
    save_json(output / "verification.json", {
        "Cases": len(copied), "Copied_Files": len(file_records), "STEP_Rows": len(all_steps),
        "All_Copy_Hashes_Match": True, "Original_Data_Unchanged": True,
        "Rerun": False, "All_Checks_Passed": True,
    })
    print(json.dumps({"Output": str(output), "Cases": len(copied),
                      "Copied_Files": len(file_records), "STEP_Rows": len(all_steps)}, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    consolidate(args.source, args.output_root)
