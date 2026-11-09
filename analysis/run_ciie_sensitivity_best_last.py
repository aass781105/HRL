"""Serial baseline sensitivity tests of completed CIIE best/last checkpoints."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_baseline_sensitivity as common
from analysis import run_state34_tail5_comparison as admission
from analysis import run_state34_tailcount_comparison as state_checks
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_state33_l1_200_vs_300 import save_json

OUTPUT = ROOT / "analysis_results/ciie_sens_base_5s_20261024"
CACHE_HRL = ROOT / "analysis_results/tailcount300_3s5_20261023/all_seed_results.csv"
CACHE_SLACK = ROOT / "analysis_results/slack0_3scenarios_5seeds/all_seed_results.csv"
CACHE_PERIODIC = ROOT / "analysis_results/periodic_3scenarios_5seeds/all_seed_results.csv"
NEW_MODELS = (("CIIE0703", 70, 30), ("CIIE0307", 30, 70), ("CIIE1000", 100, 0))
SEEDS = (1, 2, 3, 4, 5)
SHARED_0505 = "s050p050_shared"
SCHEMA = "state34_tail_negative_log_count_v1"
METRICS = {"Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
           "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh",
           "Performance_Cost": "P", "Stability_Cost": "SC", "HOLD_Count": "HOLD",
           "PPO_Count": "PPO", "Greedy_Count": "Greedy", "Release_Count": "Releases"}


def config_for(name):
    active = sorted((ROOT / "yaml_config").glob(f"*{name}.yml"))
    candidates = active or sorted(ROOT.glob(f"*/{name}.yml"))
    if len(candidates) != 1:
        raise ValueError(f"Need exactly one current/archived YAML for {name}")
    return candidates[0]


def canonical(source, method, spec, origin, source_csv, device):
    mk, td, asd, flip, mch = (float(source[k]) for k in (
        "Makespan", "Tardiness", "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count"))
    performance, stability = .5 * (mk + td), .001 * asd + .1 * flip + 2. * mch
    return {
        "Scenario": "baseline", "Method_Key": method, "Method": spec["label"], "Seed": int(source["Seed"]),
        "Model_Name": spec.get("model", ""), "Checkpoint_Phase": spec.get("phase", "reference"),
        "Checkpoint_Update": spec.get("update", ""), "Training_Stability_Ratio": spec.get("s", ""),
        "Training_Performance_Ratio": spec.get("p", ""),
        "Makespan": mk, "Tardiness": td, "Abs_Start_Time_Deviation": asd,
        "Pair_Flip_Count": int(flip), "Machine_Change_Count": int(mch),
        "Performance_Cost": performance, "Stability_Cost": stability,
        "OBJ": .5 * (performance + stability), **common.cross_objectives(performance, stability),
        "Configured_OBJ": float(source.get("Configured_OBJ", source.get("OBJ", .5 * (performance + stability)))),
        **{key: int(source[key]) for key in ("HOLD_Count", "PPO_Count", "Greedy_Count", "Release_Count")},
        "Action_Count_Definition": "requested STEP actions before terminal overrides",
        "Elapsed_Time_Sec": float(source["Elapsed_Time_Sec"]), "Device": device,
        "Checkpoint_Path": spec.get("checkpoint", ""),
        "Output_Dir": source["Output_Dir"], "Environment_SHA256": source["Environment_SHA256"],
        "Selection_Audit_Path": source.get("Selection_Audit_Path", ""),
        "Result_Source": origin, "Source_Result_CSV": str(source_csv), "Source_Method_Key": source["Method_Key"],
    }


def cached_results(shared_spec):
    rows = []
    for source in common.read_csv(CACHE_HRL):
        if source["Scenario"] == "baseline" and source["Method_Key"] == "tailcount300":
            rows.append(canonical(source, SHARED_0505, shared_spec, "cached_best_equals_last", CACHE_HRL, "cpu"))
    for source in common.read_csv(CACHE_SLACK):
        if source["Scenario"] == "baseline":
            rows.append(canonical(source, "slack0", {"label": "Slack<0 or no future machine work"},
                                  "cached_not_rerun", CACHE_SLACK, "historical_cpu"))
    for source in common.read_csv(CACHE_PERIODIC):
        if source["Scenario"] == "baseline":
            key = source["Method_Key"]
            rows.append(canonical(source, key, {"label": f"PPO every {int(key[1:])} arrivals"},
                                  "cached_not_rerun", CACHE_PERIODIC, source["Device"]))
    expected = {(m, seed) for m in (SHARED_0505, "slack0", "c01", "c05", "c10", "c15", "c20") for seed in SEEDS}
    if len(rows) != 35 or {(r["Method_Key"], r["Seed"]) for r in rows} != expected:
        raise ValueError("Need exactly 35 cached baseline trajectories")
    return rows


def verify_result(row, hashes, new=False):
    if row["Environment_SHA256"] != hashes[str(row["Seed"])]:
        raise ValueError("Paired baseline instance mismatch")
    directory = Path(row["Output_Dir"])
    if common.sha256(common.unique_file(directory, "_env_jobs.csv")) != row["Environment_SHA256"]:
        raise ValueError("Saved instance was changed")
    steps, requested, executed, _ = common.inspect_run(directory, 160, row["Method_Key"])
    for action in ("HOLD", "PPO", "Greedy"):
        if requested[action] != int(row[f"{action}_Count"]):
            raise ValueError(f"Requested action count mismatch: {action}")
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer was not cleared")
    for metric, field in (("Abs_Start_Time_Deviation", "ASD"), ("Pair_Flip_Count", "Flip"),
                          ("Machine_Change_Count", "Machine_Change")):
        common.check_close(row[metric], sum(float(r[field]) for r in steps), metric)
    common.check_close(row["OBJ"], .5 * (row["Performance_Cost"] + row["Stability_Cost"]), "OBJ_0505")
    if not new:
        return
    state_checks.verify_state_csv(directory)
    field = f"OBJ_S{round(100*row['Training_Stability_Ratio']):03d}_P{round(100*row['Training_Performance_Ratio']):03d}"
    common.check_close(row["Configured_OBJ"], row[field], "Model-ratio native OBJ")
    audit = common.read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"]:
        raise ValueError("Incomplete Greedy admission audit")
    for r in audit:
        if int(r["Selected_Count"]) != min(5, int(r["Negative_Count"])):
            raise ValueError("Greedy admission cap mismatch")
        ranked = list(zip(json.loads(r["Tail_Slacks"]), json.loads(r["Buffer_Job_IDs"])))
        expected = sorted((p for p in ranked if p[0] < 0.), key=lambda p: p[0])[:5]
        if json.loads(r["Selected_Job_IDs"]) != [jid for _, jid in expected]:
            raise ValueError("Greedy cutoff/order mismatch")


def preflight():
    import torch
    from model.hl_gate_state import HL_GATE_STATE_SCHEMA

    if HL_GATE_STATE_SCHEMA != SCHEMA:
        raise ValueError("Runtime state does not match CIIE checkpoints")
    base_path = config_for("CIIE0505")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8-sig"))
    paths = [base_path, CACHE_HRL, CACHE_SLACK, CACHE_PERIODIC, Path(__file__),
             ROOT / base["ll_ppo_model_path"], *[ROOT / p for p in common.CORE_FILES]]
    changeable = {"hl_ppo_name", "hl_ppo_model_path", "hl_obj_stability_coef", "hl_obj_performance_coef",
                  "hl_td_reward_coef", "hl_mk_reward_coef", "hl_stability_reward_coef"}
    specs, configurations = {}, {}
    for name, s, p in NEW_MODELS:
        config = config_for(name)
        values = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
        if {k: v for k, v in values.items() if k not in changeable} != {k: v for k, v in base.items() if k not in changeable}:
            raise ValueError(f"Unexpected training/configuration differences: {name}")
        if values["hl_ppo_name"] != name or values["hl_obj_stability_coef"] != s / 100 or values["hl_obj_performance_coef"] != p / 100:
            raise ValueError(f"Model ratio/name mismatch: {name}")
        metadata_path = ROOT / "trained_weights/high_level" / f"{name}_checkpoints.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["Model_Name"] != name or metadata["Last"]["Update"] != 300
                or metadata["Context"]["Manual_State_Schema"] != SCHEMA
                or metadata["Context"]["Greedy_Buffer_Selection"] != "negative_tail_slack"
                or metadata["Context"]["Greedy_Max_Orders_Per_Release"] != 5):
            raise ValueError(f"Checkpoint metadata mismatch: {name}")
        log = ROOT / "train_log/high_level" / f"train_log_{name}.csv"
        validation_log = log.with_name(f"val_log_{name}.csv")
        if [int(r["Update"]) for r in common.read_csv(log)] != list(range(1, 301)):
            raise ValueError(f"Incomplete training: {name}")
        chosen = min(common.read_csv(validation_log), key=lambda r: float(r["OBJ"]))
        if int(chosen["Update"]) != metadata["Best_Validation"]["Update"]:
            raise ValueError(f"Best-validation selection mismatch: {name}")
        configurations[name] = values
        paths.extend([config, metadata_path, log, validation_log])
        for phase, suffix in (("best_val", "b"), ("last", "l")):
            weight = ROOT / "trained_weights/high_level" / f"{name}_{phase}.pth"
            weights = torch.load(weight, map_location="cpu", weights_only=True)
            if any(weights[k].shape[1] != 34 for k in (
                    "actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight")) or weights["policy_head.weight"].shape[0] != 3:
                raise ValueError("Expected state34, HOLD/PPO/Greedy checkpoint")
            key = f"s{s:03d}p{p:03d}_{suffix}"
            specs[key] = {"model": name, "s": s / 100, "p": p / 100, "phase": phase,
                          "update": metadata["Best_Validation"]["Update"] if phase == "best_val" else 300,
                          "checkpoint": str(weight), "label": f"HRL {name} {phase}"}
            paths.append(weight)
    weight_dir = ROOT / "trained_weights/high_level"
    shared_paths = [weight_dir / f"CIIE0505{suffix}.pth" for suffix in ("_best_val", "_last", "")]
    shared_weights = [torch.load(p, map_location="cpu", weights_only=True) for p in shared_paths]
    for weights in shared_weights[1:]:
        if shared_weights[0].keys() != weights.keys() or any(not torch.equal(weights[k], shared_weights[0][k]) for k in weights):
            raise ValueError("CIIE0505 best/last are no longer identical")
    old_contract = json.loads(CACHE_HRL.with_name("manifest.json").read_text(encoding="utf-8"))
    original_weight = old_contract["checkpoint"]
    if common.sha256(shared_paths[0]) != old_contract["inputs_sha256"][original_weight]:
        raise ValueError("Cached CIIE0505 no longer matches current weights")
    if common.sha256(ROOT / base["ll_ppo_model_path"]) != old_contract["inputs_sha256"][str(ROOT / base["ll_ppo_model_path"])]:
        raise ValueError("Cached lower reference changed")
    paths.extend([*shared_paths, CACHE_HRL.with_name("manifest.json")])
    shared_spec = {"model": "CIIE0505", "s": .5, "p": .5, "phase": "best_equals_last", "update": 300,
                   "checkpoint": str(shared_paths[0]), "label": "HRL CIIE0505 best=last (cached)"}
    cached = cached_results(shared_spec)
    hashes = {str(r["Seed"]): r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_result(row, hashes)
        paths.extend([common.unique_file(row["Output_Dir"], "_env_jobs.csv"),
                      common.unique_file(row["Output_Dir"], "_ppo_release_log.csv")])
    return base_path, configurations, specs, cached, hashes, {str(p): common.sha256(p) for p in paths}


def report(rows, specs, root, complete=False):
    common.write_csv(root / "all_seed_results.csv", rows)
    labels = {key: spec["label"] for key, spec in specs.items()}
    labels.update({SHARED_0505: "HRL CIIE0505 best=last", "slack0": "Slack rule",
                   **{f"c{k:02d}": f"PPO every {k} arrivals" for k in (1, 5, 10, 15, 20)}})
    cross = []
    for s, p in common.RATIOS:
        objective = f"OBJ_S{s:03d}_P{p:03d}"
        for method, label in labels.items():
            group = [r for r in rows if r["Method_Key"] == method]
            if not group:
                continue
            if complete and len(group) != 5:
                raise ValueError(f"Incomplete result group: {method}")
            table = {"Stability_Performance_Ratio": f"{s/100:g}:{p/100:g}", "Method_Key": method,
                     "Method": label, "Cases": len(group), "Complete": len(group) == 5}
            for key, name in {**METRICS, objective: "OBJ"}.items():
                values = [float(r[key]) for r in group]
                table[name] = f"{statistics.fmean(values):.2f}({statistics.pstdev(values):.2f})"
            cross.append(table)
    common.write_csv(root / "cross_ratio_all_methods_mean_std.csv", cross)
    selected = []
    for s, p in common.RATIOS:
        ratio = f"{s/100:g}:{p/100:g}"
        local = [r for r in cross if r["Stability_Performance_Ratio"] == ratio]
        periodic = [r for r in local if r["Method_Key"].startswith("c")]
        field = f"OBJ_S{s:03d}_P{p:03d}"
        best = min(periodic, key=lambda r: statistics.fmean(float(x[field]) for x in rows if x["Method_Key"] == r["Method_Key"]))
        matching = {k for k, spec in specs.items() if spec["s"] == s/100 and spec["p"] == p/100}
        if (s, p) == (50, 50):
            matching.add(SHARED_0505)
        selected.extend(r for r in local if r["Method_Key"] in matching | {"slack0", best["Method_Key"]})
    common.write_csv(root / "objective_ratio_best_periodic_mean_std.csv", selected)
    if complete:
        steps = []
        for row in rows:
            local, _, _, _ = common.inspect_run(row["Output_Dir"], 160, row["Method_Key"])
            steps.extend({"Method_Key": row["Method_Key"], "Seed": row["Seed"], **r} for r in local)
        fields = list(dict.fromkeys(k for row in steps for k in row))
        common.write_csv(root / "all_step_results.csv", [{k: r.get(k, "") for k in fields} for r in steps])


def run_case(hrl, configs, base, values, method, spec, seed, root, device):
    import hrl_orchestrator

    local = {**values, "hl_ppo_model_path": spec["checkpoint"], "device": device}
    audit = []
    with patch.dict(common.METHODS, {method: spec["label"]}), \
         admission.audit_tail5(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        source = common.run_case(hrl, configs, base, local, config_for(spec["model"]),
                                 root, method, seed, 160, swap_candidates=50, swap_passes=50)
    audit_path = root / "selection_audits" / f"{method}_s{seed}.csv"
    # The existing CSV helper does not emit empty tables; retain an audit header for HOLD-only policies.
    import csv
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=admission.AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit)
    source["Selection_Audit_Path"] = str(audit_path)
    return canonical(source, method, spec, "new_simulation", root / "new_results.csv", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config, configurations, specs, cached, hashes, fingerprints = preflight()
    print("[PREFLIGHT] 30 new best/last tests + 35 cached trajectories; no unfinished CIIE0010; one simulation at a time.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    if not root.is_relative_to(ROOT / "analysis_results"):
        raise ValueError("Output must remain in analysis_results")
    manifest = {"Specs": specs, "Configurations": configurations, "Inputs_SHA256": fingerprints,
                "Environment_SHA256": hashes, "Seeds": list(SEEDS), "Scenario": "baseline",
                "Device": args.device, "Maximum_Simultaneous_Simulations": 1, "New_Simulations": 30,
                "Reused_Trajectories": 35, "Shared_0505": "best=last=300; one cached trajectory per seed",
                "Missing_Model": "CIIE0010 training unfinished; c01 is a periodic reference, not its model result",
                "Decision_Interval": 1, "Relocation": [50, 50], "Plots": False,
                "State_Schema": SCHEMA, "OBJ_Column": "0.5*SC+0.5*P; all five ratios have separate OBJ_S*_P* columns",
                "Notes": "Cached cases ran on CPU; fresh cases use selected device. Device floating-point differences are possible. Validation used relocation0x0; test uses50x50."}
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in manifest.items()):
            raise ValueError("Inputs/protocol changed; cannot resume")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "Created_UTC": datetime.now(timezone.utc).isoformat()})
    fresh = []
    for path in sorted((root / "completed").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_result(row, hashes, True)
        fresh.append(row)
    done = {(r["Method_Key"], r["Seed"]) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate completed tests")
    report(cached + fresh, specs, root)
    hrl, configs = import_project_modules(config, args.device)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    base, start = copy.deepcopy(vars(configs)), time.monotonic()
    for method, spec in specs.items():
        for seed in SEEDS:
            if (method, seed) in done:
                continue
            print(f"[START {len(fresh)+1}/30] {spec['model']} {spec['phase']} update={spec['update']} seed={seed}", flush=True)
            save_json(root / "progress.json", {"New_Completed": len(fresh), "New_Total": 30, "Reused_Trajectories": 35,
                      "Running": {"Model": spec["model"], "Phase": spec["phase"], "Seed": seed},
                      "Maximum_Simultaneous_Simulations": 1, "Elapsed_Seconds": time.monotonic()-start})
            row = run_case(hrl, configs, base, configurations[spec["model"]], method, spec, seed, root, args.device)
            verify_result(row, hashes, True)
            save_json(root / "completed" / f"{method}_s{seed}.json", row)
            fresh.append(row)
            common.write_csv(root / "new_results.csv", fresh)
            report(cached + fresh, specs, root)
            field = f"OBJ_S{round(100*spec['s']):03d}_P{round(100*spec['p']):03d}"
            print(f"[DONE {len(fresh)}/30] {method} seed{seed} OBJ_native={row[field]:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f}", flush=True)
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
    if len(fresh) != 30:
        raise RuntimeError("Incomplete tests")
    for path, wanted in fingerprints.items():
        if common.sha256(path) != wanted:
            raise ValueError(f"Protected input changed: {path}")
    report(cached + fresh, specs, root, True)
    save_json(root / "progress.json", {"New_Completed": 30, "New_Total": 30, "Reused_Trajectories": 35,
              "Running": None, "Maximum_Simultaneous_Simulations": 1, "Elapsed_Seconds": time.monotonic()-start})
    save_json(root / "verification.json", {"New_Tests": 30, "Reused_Trajectories": 35,
              "Total_Trajectories": 65, "STEP_Rows": 10400, "Inputs_Unchanged": True, "All_Checks_Passed": True})
    print(f"[COMPLETE] 30 new + 35 cached: {root}", flush=True)


if __name__ == "__main__":
    main()
