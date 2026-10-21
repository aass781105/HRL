"""Validate saved paired branches, including shortened Windows run labels."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_state32_counterfactual as cf
from analysis import validate_op1_slack_matched as matched
from analysis.run_baseline_sensitivity import check_close, inspect_run, read_csv, sha256, unique_file, write_csv
from analysis.summarize_op1_slack_validation import main as summarize


def key(row):
    return row["Scenario"], int(row["Seed"]), int(row["Event"])


def main():
    output = matched.OUTPUT
    manifest = json.loads((output / "manifest.json").read_text())
    for name, fingerprint in manifest["inputs_sha256"].items():
        assert sha256(Path(name)) == fingerprint, name
    results = read_csv(cf.SOURCE / "all_seed_results.csv")
    records = read_csv(output / "all_native_greedy_events.csv")
    selected = matched.select_pairs(records)
    write_csv(output / "selected_pairs.csv", selected)
    caches = [json.loads(path.read_text()) for path in (output / "counterfactuals" / "completed").glob("*.json")]
    assert len(caches) == 6, f"Expected six finished interventions, got {len(caches)}"
    assert len({key(row) for row in caches}) == 6
    assert {key(row) for row in caches} == {key(row) for row in selected}
    validated = []
    for row in selected:
        branch = next(r for r in caches if key(r) == key(row))
        source = matched.source_row(results, row["Scenario"], int(row["Seed"]))
        boundary_path = output / "counterfactuals" / "boundaries" / (branch["Case"] + "_PPO.json")
        boundary = json.loads(boundary_path.read_text())
        assert cf.digest(boundary["Before"]["Snapshot"]) == row["Preaction_SHA256"]
        assert branch["Preaction_SHA256"] == row["Preaction_SHA256"]
        actual, _, _, _ = inspect_run(branch["Output_Dir"], 160, "intervention")
        expected, _, _, _ = inspect_run(source["Output_Dir"], 160, "state32")
        cf.compare_steps(actual, expected, int(row["Event"]) - 1)
        assert int(actual[int(row["Event"]) - 1]["Action_Executed"]) == 1
        assert int(actual[-1]["Buffer_Jobs_After"]) == 0
        assert sha256(unique_file(branch["Output_Dir"], "_env_jobs.csv")) == source["Environment_SHA256"]
        check_close(branch["SC"], .001 * branch["ASD"] + .1 * branch["Flip"] + 2 * branch["MCh"], "SC")
        check_close(branch["OBJ"], .25 * (branch["MK"] + branch["TD"]) + .5 * branch["SC"], "OBJ")
        check_close(branch["Delta_OBJ_vs_Native"], branch["OBJ"] - float(source["OBJ"]), "Final delta")
        for metric, event_field in (("ASD", "ASD"), ("Flip", "Flip"), ("MCh", "Machine_Change")):
            check_close(branch[metric], sum(float(r[event_field]) for r in actual), metric)
        final_td = 0.0
        with unique_file(source["Output_Dir"], "_env_jobs.csv").open(encoding="utf-8-sig", newline="") as stream:
            import csv
            jobs = list(csv.DictReader(stream))
        for job in jobs:
            final_td += max(0., float(boundary["Final_Finish"][str(job["job_id"])]) - float(job["due_date"]))
        check_close(branch["TD"], final_td, "Per-job final TD")
        validated.append({**branch, "Recorded_Case": branch["Case"], "Case": row["Case"]})
    for scenario, seed in matched.TRACES:
        trace = json.loads((output / "collected" / f"{scenario}_s{seed}.json").read_text())
        source = matched.source_row(results, scenario, seed)
        actual, _, _, _ = inspect_run(trace["Output_Dir"], 160, "probe_collection")
        expected, _, _, _ = inspect_run(source["Output_Dir"], 160, "state32")
        cf.compare_steps(actual, expected, 160)
        check_close(trace["Native_Final"]["OBJ"], source["OBJ"], "Native collected OBJ")
    write_csv(output / "validated_interventions.csv", validated)
    matched.report(records, selected, validated)
    summarize()
    verification = {
        "Native_Replays_All_160_STEP_Rows_Verified": len(matched.TRACES),
        "Native_Greedy_Events": len(records), "Validated_PPO_Interventions": len(validated),
        "Shared_Preaction_Snapshot_And_RNG": True, "Prefixes_And_Exogenous_Streams_Verified": True,
        "Final_TD_Stability_OBJ_Verified": True, "Terminal_Buffers_Empty": True,
        "Protected_Inputs_Unchanged": True,
        "Analysis_Label_Aliases": {r["Case"]: r["Recorded_Case"] for r in validated},
        "Limitations": ["One selected seed per scenario, exploratory not independent accuracy.",
                        "Matching uses ordinary slack and OP1 sign, never future OBJ or candidate TD.",
                        "Original policy continues after the intervention; future actions may change.",
                        "Initial failed long-label startup folders have no completed result and are excluded."]}
    (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print("[VERIFIED] Three native replays and six same-state interventions.")


if __name__ == "__main__":
    main()
