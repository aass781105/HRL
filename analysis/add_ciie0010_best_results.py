"""Evaluate a frozen CIIE0010 best checkpoint and extend the existing sensitivity tables."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_ciie_sensitivity_best_last as evaluation

common = evaluation.common
METHOD = "s000p100_b"
TABLE_FILES = (
    "all_seed_results.csv", "new_results.csv", "all_step_results.csv",
    "cross_ratio_all_methods_mean_std.csv", "objective_ratio_best_periodic_mean_std.csv",
    "manifest.json", "progress.json", "verification.json",
)


def combine(previous, fresh):
    if len(previous) != 65 or len({(r["Method_Key"], int(r["Seed"])) for r in previous}) != 65:
        raise ValueError("Expected 65 distinct original trajectories")
    if any(r["Method_Key"] == METHOD for r in previous):
        raise ValueError("CIIE0010 already imported; do not duplicate it")
    if len(fresh) != 5 or {(r["Method_Key"], int(r["Seed"])) for r in fresh} != {
            (METHOD, seed) for seed in evaluation.SEEDS}:
        raise ValueError("Need exactly five CIIE0010 best trajectories")
    return previous + fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = evaluation.OUTPUT
    extension = root / "add0010_best"
    base_config, _, _, _, hashes, _ = evaluation.preflight()
    previous = common.read_csv(root / "all_seed_results.csv")
    original_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if len(previous) != 65 or any(r["Method_Key"] == METHOD for r in previous):
        raise ValueError("Expected the completed, unextended 65-case report")
    for path, digest in original_manifest["Inputs_SHA256"].items():
        if common.sha256(path) != digest:
            raise ValueError(f"Original evaluation input changed: {path}")
    for row in previous:
        numeric = {k: float(row[k]) for k in ("OBJ", "Performance_Cost", "Stability_Cost",
                   "Training_Stability_Ratio", "Training_Performance_Ratio") if row[k] != ""}
        evaluation.verify_result({**row, **numeric}, hashes, row["Result_Source"] == "new_simulation")

    if not args.resume:
        config_path = evaluation.config_for("CIIE0010")
        values = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        base_values = yaml.safe_load(base_config.read_text(encoding="utf-8-sig"))
        permitted = {"hl_ppo_name", "hl_ppo_model_path", "hl_obj_stability_coef", "hl_obj_performance_coef",
                     "hl_td_reward_coef", "hl_mk_reward_coef", "hl_stability_reward_coef"}
        if {k: v for k, v in values.items() if k not in permitted} != {
                k: v for k, v in base_values.items() if k not in permitted}:
            raise ValueError("CIIE0010 configuration differs beyond the sensitivity ratio")
        for key, expected in {"hl_ppo_name": "CIIE0010", "hl_obj_stability_coef": 0.,
                              "hl_obj_performance_coef": 1., "hl_td_reward_coef": .25,
                              "hl_mk_reward_coef": .25, "hl_stability_reward_coef": 0.}.items():
            if values[key] != expected:
                raise ValueError(f"Unexpected CIIE0010 setting: {key}")
        metadata_path = ROOT / "trained_weights/high_level/CIIE0010_checkpoints.json"
        metadata_text = metadata_path.read_text(encoding="utf-8")
        metadata = json.loads(metadata_text)
        selected = metadata["Best_Validation"]
        context = metadata["Context"]
        if (metadata["Model_Name"] != "CIIE0010" or context["Manual_State_Schema"] != evaluation.SCHEMA
                or context["Greedy_Max_Orders_Per_Release"] != 5
                or context["Greedy_Buffer_Selection"] != "negative_tail_slack"):
            raise ValueError("CIIE0010 checkpoint schema/admission mismatch")
        validation_path = ROOT / "train_log/high_level/val_log_CIIE0010.csv"
        if validation_path.exists():
            validation = common.read_csv(validation_path)
        else:
            cases = common.read_csv(validation_path.with_name("val_case_log_CIIE0010.csv"))
            validation = []
            for update in sorted({int(r["Update"]) for r in cases}):
                group = [r for r in cases if int(r["Update"]) == update]
                if {(r["Scenario"], int(r["Seed"])) for r in group} == {
                        (r["Scenario"], r["Seed"]) for r in selected["Case_Plan"]} and len(group) == selected["Case_Count"]:
                    validation.append({"Update": update, "OBJ": statistics.fmean(float(r["OBJ"]) for r in group)})
        best = min(validation, key=lambda r: float(r["OBJ"]))
        if int(best["Update"]) != selected["Update"]:
            raise ValueError("Checkpoint metadata and validation log disagree")
        common.check_close(best["OBJ"], selected["OBJ"], "Selected validation OBJ")
        extension.mkdir(exist_ok=False)
        snapshot = extension / "CIIE0010_best_val.pth"
        source_weight = Path(selected["Weight_Path"])
        before = common.sha256(source_weight)
        shutil.copy2(source_weight, snapshot)
        if (before != common.sha256(snapshot) or before != common.sha256(source_weight)
                or metadata_text != metadata_path.read_text(encoding="utf-8")):
            raise ValueError("Checkpoint changed during snapshot; no tests started")
        spec = {"model": "CIIE0010", "s": 0., "p": 1., "phase": "best_val", "update": selected["Update"],
                "checkpoint": str(snapshot), "label": "HRL CIIE0010 best_val"}
        protected = {str(p): common.sha256(p) for p in (
            snapshot, config_path, Path(__file__), ROOT / values["ll_ppo_model_path"],
            *[ROOT / p for p in common.CORE_FILES], *[root / p for p in TABLE_FILES])}
        evaluation.save_json(extension / "manifest.json", {
            "Created_UTC": datetime.now(timezone.utc).isoformat(), "Spec": spec, "Values": values,
            "Source_Checkpoint": str(source_weight), "Checkpoint_Metadata_Snapshot": metadata,
            "Protected_SHA256": protected, "Device": args.device, "Decision_Interval": 1,
            "Relocation": [50, 50], "Seeds": list(evaluation.SEEDS), "Plots": False,
            "Maximum_Simultaneous_Simulations": 1,
            "Note": "Best-so-far frozen at evaluation start; original training files are never modified.",
        })
    contract = json.loads((extension / "manifest.json").read_text(encoding="utf-8"))
    if contract["Device"] != args.device:
        raise ValueError("Resume device differs from the frozen protocol")
    for path, digest in contract["Protected_SHA256"].items():
        if common.sha256(path) != digest:
            raise ValueError(f"Frozen evaluation input changed: {path}")
    spec, values = contract["Spec"], contract["Values"]
    import torch
    weights = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
    if (weights["actor_trunk.blocks.0.linear.weight"].shape[1] != 34
            or weights["policy_head.weight"].shape[0] != 3):
        raise ValueError("Expected state34 and HOLD/PPO/Greedy actions")
    del weights
    hrl, configs = evaluation.import_project_modules(base_config, args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    base, fresh, start = copy.deepcopy(vars(configs)), [], time.monotonic()
    for seed in evaluation.SEEDS:
        completed = extension / "completed" / f"{METHOD}_s{seed}.json"
        if completed.exists():
            row = json.loads(completed.read_text(encoding="utf-8"))
        else:
            print(f"[START {len(fresh)+1}/5] CIIE0010 best update={spec['update']} seed={seed}", flush=True)
            evaluation.save_json(extension / "progress.json", {"Completed": len(fresh), "Total": 5, "Running_Seed": seed})
            row = evaluation.run_case(hrl, configs, base, values, METHOD, spec, seed, extension, args.device)
            evaluation.verify_result(row, hashes, True)
            evaluation.save_json(completed, row)
        evaluation.verify_result(row, hashes, True)
        fresh.append(row)
        common.write_csv(extension / "new_results.csv", fresh)
        print(f"[DONE {len(fresh)}/5] seed={seed} MK={float(row['Makespan']):.2f} TD={float(row['Tardiness']):.2f} "
              f"SC={float(row['Stability_Cost']):.2f} OBJ={float(row['OBJ_S000_P100']):.2f}", flush=True)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    combined = combine(previous, fresh)
    for path, digest in contract["Protected_SHA256"].items():
        if common.sha256(path) != digest:
            raise ValueError(f"Input/report changed during evaluation: {path}")
    # Preserve the prior report byte-for-byte before extending its tables.
    backup = extension / "previous_report"
    backup.mkdir(exist_ok=False)
    for name in TABLE_FILES:
        shutil.copy2(root / name, backup / name)
    specs = {**original_manifest["Specs"], METHOD: spec}
    evaluation.report(combined, specs, root, complete=True)
    common.write_csv(root / "new_results.csv", common.read_csv(backup / "new_results.csv") + fresh)
    evaluation.save_json(root / "manifest.json", {
        **original_manifest, "Specs": specs,
        "Configurations": {**original_manifest["Configurations"], "CIIE0010": values},
        "New_Simulations": 35, "Missing_Model": "CIIE0010 last not evaluated; frozen best checkpoint is included",
        "Additional_Evaluation_Manifest": str(extension / "manifest.json"),
    })
    check = common.read_csv(root / "all_seed_results.csv")
    if len(check) != 70 or check[:65] != previous:
        raise ValueError("Merged report changed existing trajectory values")
    with (root / "all_step_results.csv").open(encoding="utf-8-sig", newline="") as handle:
        import csv
        step_count = sum(1 for _ in csv.DictReader(handle))
    if step_count != 11200:
        raise ValueError("Expected 70 trajectories, each with 160 STEP records")
    evaluation.save_json(root / "verification.json", {
        "New_Tests": 35, "Reused_Trajectories": 35, "Total_Trajectories": 70, "STEP_Rows": step_count,
        "Inputs_Unchanged": True, "Existing_65_Trajectories_Unchanged": True,
        "CIIE0010_Added_Tests": 5, "CIIE0010_Checkpoint_Update": spec["update"], "All_Checks_Passed": True,
    })
    evaluation.save_json(root / "progress.json", {
        "New_Completed": 35, "New_Total": 35, "Reused_Trajectories": 35, "Running": None,
        "Maximum_Simultaneous_Simulations": 1,
    })
    evaluation.save_json(extension / "progress.json", {
        "Completed": 5, "Total": 5, "Running_Seed": None, "Imported_Into_Parent": True,
        "Elapsed_Seconds": time.monotonic()-start,
    })
    print(f"[COMPLETE] CIIE0010 best seed1-5 imported; 70 trajectories / {step_count} STEP rows", flush=True)


if __name__ == "__main__":
    main()
