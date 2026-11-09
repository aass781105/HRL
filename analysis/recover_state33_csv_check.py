"""Recover a completed native run after a CSV checker formatting error."""

import json
from pathlib import Path

from analysis import run_mix_state33_comparison as evaluation


def main():
    values, cached, hashes, inputs, _ = evaluation.preflight()
    root = evaluation.OUTPUT
    manifest_path = root / "manifest.json"
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = {key for key in inputs if inputs[key] != saved["inputs_sha256"].get(key)}
    assert changed == {str(Path(evaluation.__file__))}, changed
    recovered = []
    for audit in (root / "selection_audits").glob("*.csv"):
        scenario, seed_text = audit.stem.rsplit("_s", 1)
        seed = int(seed_text)
        name = {"baseline": "base", "urgent": "urg", "burst_cluster": "burst"}[scenario]
        paths = list((root / "runs" / scenario / "s33").glob(f"*_{name}_s33_s{seed}_seed{seed:03d}"))
        assert len(paths) == 1
        output = paths[0]
        native = evaluation.read_csv(evaluation.unique_file(output, "_ppo_release_log.csv"))
        end = native[-1]
        assert end["Record_Type"] == "END"
        _, counts, _, _ = evaluation.inspect_run(output, 160, "state33")
        source = {
            "Scenario": scenario, "Seed": seed, "Method_Key": "state33",
            "Makespan": end["Makespan"], "Tardiness": end["Total_Tardiness"],
            "Abs_Start_Time_Deviation": end["ASD_Total"],
            "Pair_Flip_Count": end["Flip_Total"], "Machine_Change_Count": end["Machine_Change_Total"],
            "OBJ": end["OBJ"], "Release_Count": end["Release_Count"],
            "Elapsed_Time_Sec": end["Solve_Time_Sec"], "Output_Dir": str(output),
            "Environment_SHA256": evaluation.sha256(evaluation.unique_file(output, "_env_jobs.csv")),
            "Checkpoint_Path": str(evaluation.ROOT / values["hl_ppo_model_path"]),
            "Selection_Audit_Path": str(audit),
            **{f"{key}_Count": counts[key] for key in ("HOLD", "PPO", "Greedy")},
        }
        row = evaluation.canonical_row(source, "state33", root / "new_model_results.csv", "new_simulation")
        evaluation.verify_row(row, hashes)
        recovered.append(row)
    assert len(recovered) == 1, "Only the completed urgent seed 1 is being recovered"
    assert recovered[0]["Scenario"] == "urgent" and recovered[0]["Seed"] == 1
    assert not (root / "new_model_results.csv").exists()
    backup = root / "manifest_before_csv_parser_fix.json"
    assert not backup.exists()
    backup.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    saved["inputs_sha256"] = inputs
    saved["checker_revision"] = {
        "reason": "Accept numeric CSV buffer counts such as 1.000000; persist completed run results",
        "previous_manifest": str(backup), "recovered_from_native_END": ["urgent:1"],
        "scheduling_and_model_changes": False,
    }
    manifest_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    evaluation.write_csv(root / "new_model_results.csv", recovered)
    evaluation.write_csv(root / "all_seed_results.csv", recovered + cached)
    print("Recovered urgent seed 1 from its complete native END record; all checks passed.")


if __name__ == "__main__":
    main()
