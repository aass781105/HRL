"""Combine fresh sensitivity models with explicitly attributed prior controls."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    METRICS, check_close, create_reports, read_csv, sha256,
    validate_results, write_csv,
)


def finalize(root, source):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "reuse_source" in manifest:
        raise FileExistsError("This report has already been finalized")
    for name, expected in manifest["inputs_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Evaluation input changed: {name}")
    seeds = manifest["protocol"]["seeds"]
    horizon = manifest["protocol"]["horizon"]
    methods = manifest["protocol"]["methods"]
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for key in ("seeds", "horizon", "device", "decision_interval"):
        if source_manifest["protocol"][key] != manifest["protocol"][key]:
            raise ValueError(f"Reference protocol mismatch: {key}")
    # Only Greedy-specific implementation changes may differ for these PPO-only controls.
    allowed_changes = {"hrl_orchestrator.py", "greedy_insertion.py", "lower_schedule_validation.py"}
    for name, expected in manifest["inputs_sha256"].items():
        if name.endswith(".py") and name not in allowed_changes:
            if source_manifest["inputs_sha256"].get(name) != expected:
                raise ValueError(f"Reference implementation mismatch: {name}")
    ll_path = manifest["yaml_configs"]["s050p050"]["ll_ppo_model_path"]
    if source_manifest["inputs_sha256"].get(ll_path) != manifest["inputs_sha256"].get(ll_path):
        raise ValueError("Reference lower PPO checkpoint differs")
    source_csv = source / "all_seed_results.csv"
    old = read_csv(source_csv)
    validate_results(old, seeds, horizon, complete=True,
                     methods=source_manifest["protocol"]["methods"])
    fresh = read_csv(root / "all_seed_results.csv")
    validate_results(fresh, seeds, horizon, methods=methods)
    models = {key: label for key, label in methods.items()
              if key.startswith("s") and key != "slack0"}
    new_models = [row for row in fresh if row["Method_Key"] in models]
    validate_results(new_models, seeds, horizon, complete=True, methods=models)
    controls = set(methods) - set(models)
    references = [row for row in old if row["Method_Key"] in controls]
    validate_results(references, seeds, horizon, complete=True, methods=controls)
    index = {(row["Method_Key"], int(row["Seed"])): row for row in references}
    duplicates = [row for row in fresh if row["Method_Key"] in controls]
    for row in duplicates:
        prior = index[(row["Method_Key"], int(row["Seed"]))]
        if row["Environment_SHA256"] != prior["Environment_SHA256"]:
            raise ValueError("Reference environment mismatch")
        for metric in METRICS:
            if metric != "Elapsed_Time_Sec":
                check_close(row[metric], prior[metric], metric)
    for row in references:
        if int(row["Greedy_Count"]) or int(row["Executed_Greedy_Count"]):
            raise ValueError("Cannot reuse a control that called Greedy")
        row.update(Greedy_Swap_Candidates=source_manifest["protocol"]["greedy_swap"][0],
                   Greedy_Swap_Passes=source_manifest["protocol"]["greedy_swap"][1],
                   Local_Search_Operator="not_used", Result_Source="reused_no_greedy",
                   Source_Result_CSV=str(source_csv.resolve()))
    combined = new_models + references
    validate_results(combined, seeds, horizon, complete=True, methods=methods)
    write_csv(root / "fresh_simulation_results.csv", fresh)
    write_csv(root / "redundant_reference_results.csv", duplicates)
    write_csv(root / "all_seed_results.csv", combined)
    manifest["reuse_source"] = {
        "results_path": str(source_csv.resolve()), "results_sha256": sha256(source_csv),
        "manifest_sha256": sha256(source / "manifest.json"),
        "reused_cases": len(references), "fresh_model_cases": len(new_models),
        "redundant_reference_checks": len(duplicates),
        "greedy_only_changed_files": sorted(allowed_changes),
        "finalized_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["finalizer_sha256"] = sha256(__file__)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    create_reports(root, combined, seeds, horizon)
    readme = root / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") +
        f"\n## Provenance\n\n{len(new_models)} fresh model cases plus {len(references)} prior controls "
        f"are reported. {len(duplicates)} unnecessarily repeated controls matched the originals "
        "on all non-runtime metrics and are archived separately, not double-counted. "
        "The redundant control run was stopped; incomplete run folders are excluded. "
        "S0/P100 has not been tested and is not substituted by the every-arrival PPO control. "
        "Prior controls never invoke Greedy; their original runtime and logs are retained.\n",
        encoding="utf-8")
    print(f"[FINALIZED] {len(new_models)} new models + {len(references)} reused controls: {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    args = parser.parse_args()
    finalize(args.output_root.resolve(), args.source_root.resolve())
