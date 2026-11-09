"""Complete five fixed-PPO cadences serially, reusing paired baseline cases."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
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

from analysis.run_baseline_sensitivity import (
    CORE_FILES, OBJ_FIELDS, apply_test_relocation, check_close, cross_objectives,
    inspect_run, read_csv, sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_state33_l1_200_vs_300 import save_json

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015/all_seed_results.csv"
SLACK = ROOT / "analysis_results/slack0_3scenarios_5seeds/all_seed_results.csv"
OUTPUT = ROOT / "analysis_results/periodic_3scenarios_5seeds"
SCENARIOS = ("baseline", "urgent", "burst_cluster")
SEEDS, CADENCES = (1, 2, 3, 4, 5), (1, 5, 10, 15, 20)
METHODS = {f"c{k:02d}": f"PPO every {k} arrivals" for k in CADENCES}
METRICS = {
    "Makespan": "MK", "Tardiness": "TD", "Abs_Start_Time_Deviation": "ASD",
    "Pair_Flip_Count": "Flip", "Machine_Change_Count": "MCh",
    "Performance_Cost": "P", "Stability_Cost": "SC", "OBJ": "OBJ",
    "HOLD_Count": "HOLD", "PPO_Count": "PPO", "Greedy_Count": "Greedy",
    "Release_Count": "Releases", **{k: k for k in OBJ_FIELDS},
}


def find_config():
    primary = ROOT / "yaml_config/CIIE0505.yml"
    candidates = [primary] if primary.is_file() else sorted(ROOT.glob("*/CIIE0505.yml"))
    if len(candidates) != 1:
        raise ValueError("Need exactly one current or archived CIIE0505 YAML")
    return candidates[0]


def canonical_row(source, origin, source_csv, device):
    mk, td, asd, flip, mch = (float(source[k]) for k in (
        "Makespan", "Tardiness", "Abs_Start_Time_Deviation", "Pair_Flip_Count", "Machine_Change_Count"))
    method = source["Method_Key"]
    performance = .5 * (mk + td)
    stability = .001 * asd + .1 * flip + 2. * mch
    return {
        "Scenario": source["Scenario"], "Method_Key": method, "Method": METHODS[method],
        "Cadence": int(method[1:]), "Seed": int(source["Seed"]),
        "Makespan": mk, "Tardiness": td, "Abs_Start_Time_Deviation": asd,
        "Pair_Flip_Count": int(flip), "Machine_Change_Count": int(mch),
        "Performance_Cost": performance, "Stability_Cost": stability,
        "OBJ": .5 * (performance + stability), **cross_objectives(performance, stability),
        **{k: int(source.get(k, 0)) for k in (
            "HOLD_Count", "PPO_Count", "Greedy_Count", "Executed_HOLD_Count",
            "Executed_PPO_Count", "Executed_Greedy_Count", "Release_Count",
            "Forced_Last_Release_Count", "Terminal_Flush_Count")},
        "Action_Count_Definition": "requested STEP actions before terminal overrides",
        "Elapsed_Time_Sec": float(source["Elapsed_Time_Sec"]), "Device": device,
        "Output_Dir": source["Output_Dir"], "Environment_SHA256": source["Environment_SHA256"],
        "Result_Source": origin, "Source_Result_CSV": str(source_csv),
        "Source_Output_Dir": source.get("Source_Output_Dir", source["Output_Dir"]),
    }


def load_baseline():
    rows = [canonical_row(r, "cached_not_rerun", SOURCE, "cpu")
            for r in read_csv(SOURCE) if r["Method_Key"] in METHODS]
    expected = {(m, seed) for m in METHODS for seed in SEEDS}
    if (len(rows) != 25 or {(r["Method_Key"], r["Seed"]) for r in rows} != expected
            or any(r["Scenario"] != "baseline" for r in rows)):
        raise ValueError("Need exactly 25 cached baseline periodic cases")
    return rows


def verify_case(row, hashes):
    directory = Path(row["Output_Dir"])
    expected = hashes[f"{row['Scenario']}:{row['Seed']}"]
    if row["Environment_SHA256"] != expected or sha256(unique_file(directory, "_env_jobs.csv")) != expected:
        raise ValueError("Case differs from the paired Slack/CIIE environment")
    steps, requested, executed, flushes = inspect_run(directory, 160, row["Method_Key"])
    for action in ("HOLD", "PPO", "Greedy"):
        if requested[action] != int(row[f"{action}_Count"]) or executed[action] != int(row[f"Executed_{action}_Count"]):
            raise ValueError(f"Action count mismatch: {action}")
    if requested["Greedy"] or executed["Greedy"] or int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Periodic strategy used Greedy or left terminal jobs unscheduled")
    if flushes != int(row["Terminal_Flush_Count"]):
        raise ValueError("Terminal flush count mismatch")
    for metric, field in (("Abs_Start_Time_Deviation", "ASD"),
                          ("Pair_Flip_Count", "Flip"), ("Machine_Change_Count", "Machine_Change")):
        check_close(row[metric], sum(float(r[field]) for r in steps), metric)
    check_close(row["OBJ"], .25 * (float(row["Makespan"]) + float(row["Tardiness"]))
                + .5 * (.001 * float(row["Abs_Start_Time_Deviation"])
                        + .1 * float(row["Pair_Flip_Count"]) + 2. * float(row["Machine_Change_Count"])), "OBJ")
    return steps


def preflight(config):
    values = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    if any(values.get(k) != v for k, v in {
        "hl_ppo_name": "CIIE0505", "event_horizon": 160, "init_jobs": 50,
        "hl_obj_stability_coef": .5, "hl_obj_performance_coef": .5,
        "hl_action_mode": "lower_methods", "ll_rollout_k": 1,
    }.items()):
        raise ValueError("CIIE0505 archive no longer matches the paired experiment")
    reference = read_csv(SLACK)
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in reference}
    if len(reference) != 15 or len(hashes) != 15:
        raise ValueError("Need all 15 paired Slack instances")
    manifest_path = SOURCE.with_name("manifest.json")
    contract = json.loads(manifest_path.read_text(encoding="utf-8"))
    historical_hashes = {key.replace("\\", "/"): value
                         for key, value in contract["inputs_sha256"].items()}
    for filename in ("model/ll_dan_model.py", "ll_fjsp_env.py", "dynamic_job_stream.py",
                     "hl_env_scenarios.py", "stability_metrics.py", "lower_schedule_validation.py",
                     values["ll_ppo_model_path"]):
        key = filename.replace("\\", "/")
        if historical_hashes.get(key) != sha256(ROOT / filename):
            raise ValueError(f"Historical lower/environment code changed: {filename}")
    baseline = load_baseline()
    protected = [config, SOURCE, SLACK, manifest_path, Path(__file__),
                 ROOT / values["ll_ppo_model_path"], *[ROOT / p for p in CORE_FILES]]
    for row in baseline:
        verify_case(row, hashes)
        protected.extend(p for p in Path(row["Output_Dir"]).rglob("*.csv") if p.is_file())
    return values, baseline, hashes, {str(p): sha256(p) for p in protected}


def sort_rows(rows):
    return sorted(rows, key=lambda r: (SCENARIOS.index(r["Scenario"]), r["Cadence"], r["Seed"]))


def report(rows, root, complete):
    write_csv(root / "all_seed_results.csv", sort_rows(rows))
    tables, numeric = [], []
    for scenario in (*SCENARIOS, "All"):
        for method in METHODS:
            group = [r for r in rows if r["Method_Key"] == method
                     and (scenario == "All" or r["Scenario"] == scenario)]
            if not group:
                continue
            expected = 15 if scenario == "All" else 5
            if complete and len(group) != expected:
                raise ValueError(f"Incomplete summary: {scenario}/{method}")
            table = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method],
                     "Cases": len(group), "Complete": len(group) == expected}
            stats = dict(table)
            for key, label in METRICS.items():
                vals = [float(r[key]) for r in group]
                mean, std = statistics.fmean(vals), statistics.pstdev(vals)
                table[label] = f"{mean:.2f}({std:.2f})"
                stats[key + "_Mean"], stats[key + "_Std"] = mean, std
            tables.append(table)
            numeric.append(stats)
    write_csv(root / "comparison_table.csv", tables)
    write_csv(root / "summary_statistics.csv", numeric)
    for scenario in SCENARIOS:
        write_csv(root / "tables" / f"{scenario}.csv", [r for r in tables if r["Scenario"] == scenario])
    if complete:
        per_seed = []
        for seed in SEEDS:
            for method in METHODS:
                group = [r for r in rows if r["Seed"] == seed and r["Method_Key"] == method]
                per_seed.append({"Seed": seed, "Method_Key": method,
                                 **{k: statistics.fmean(float(r[k]) for r in group) for k in METRICS}})
        write_csv(root / "per_seed_three_scenarios.csv", per_seed)
        steps = []
        for row in sort_rows(rows):
            local, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
            steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"],
                          "Seed": row["Seed"], **r} for r in local)
        fields = list(dict.fromkeys(k for row in steps for k in row))
        write_csv(root / "all_step_results.csv", [{k: row.get(k, "") for k in fields} for row in steps])


def run_case(hrl, configs, base, values, scenario, cadence, seed, root, device):
    method = f"c{cadence:02d}"
    run_root = configure(configs, base, values, scenario, method, seed, root)
    configs.device = device
    configs.hl_gate_policy = "fixed_cadence_ppo"
    configs.hl_gate_cadence = cadence
    apply_test_relocation(configs, 0, 0)  # No Greedy action is used by any periodic policy.
    console = root / "console" / f"{scenario}_{method}_s{seed}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle):
        mk, stats = hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(configs.interarrival_mean), burst_K=int(configs.burst_size),
            plot_global_dir=str(run_root), write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    steps, requested, executed, flushes = inspect_run(output, 160, method)
    source = {
        "Scenario": scenario, "Method_Key": method, "Seed": seed, "Makespan": mk,
        "Tardiness": stats["total_tardiness"], "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "Release_Count": stats["release_count"], "Elapsed_Time_Sec": stats["elapsed_time_sec"],
        "Output_Dir": str(output), "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Forced_Last_Release_Count": sum(int(r["Forced_Last_Release"]) for r in steps),
        "Terminal_Flush_Count": flushes,
        **{f"{action}_Count": requested[action] for action in ("HOLD", "PPO", "Greedy")},
        **{f"Executed_{action}_Count": executed[action] for action in ("HOLD", "PPO", "Greedy")},
    }
    row = canonical_row(source, "new_simulation", root / "new_results.csv", device)
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = find_config()
    values, baseline, hashes, fingerprints = preflight(config)
    print("[PREFLIGHT] 25 cached baseline + 50 new urgent/burst cases; maximum simultaneous simulations=1.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    if not root.is_relative_to(ROOT / "analysis_results"):
        raise ValueError("Output must remain inside analysis_results")
    manifest = {
        "Config_Path": str(config), "Config_Snapshot": values, "Inputs_SHA256": fingerprints,
        "Environment_SHA256": hashes, "Scenarios": list(SCENARIOS), "Seeds": list(SEEDS),
        "Cadences": list(CADENCES), "New_Cases": 50, "Reused_Baseline_Cases": 25,
        "Maximum_Simultaneous_Simulations": 1, "New_Case_Device": args.device,
        "Cached_Baseline_Device": "cpu", "CPU_Threads": 1, "Horizon": 160,
        "Decision_Interval": 1, "Plots": False,
        "Objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
        "Notes": "No upper model is loaded. No Greedy is used. CPU historical cases and GPU new cases share instances and lower checkpoint; floating-point device differences are possible. Existing runs/training are never changed.",
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in manifest.items()):
            raise ValueError("Inputs/protocol changed; cannot resume")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "Created_UTC": datetime.now(timezone.utc).isoformat()})
        for row in baseline:
            source = Path(row["Output_Dir"])
            destination = root / "runs" / "baseline" / row["Method_Key"] / f"seed{row['Seed']:03d}"
            destination.mkdir(parents=True, exist_ok=False)
            for path in source.glob("*.csv"):
                target = destination / path.name
                shutil.copy2(path, target)
                if sha256(path) != sha256(target):
                    raise ValueError("Cached baseline copy failed")
            row["Output_Dir"] = str(destination)
            verify_case(row, hashes)
        write_csv(root / "cached_baseline.csv", baseline)
    if args.resume:
        baseline = read_csv(root / "cached_baseline.csv")
        baseline = [canonical_row(r, "cached_not_rerun", SOURCE, "cpu") for r in baseline]
        for row in baseline:
            verify_case(row, hashes)
    fresh = []
    for path in sorted((root / "completed").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_case(row, hashes)
        fresh.append(row)
    keys = {(r["Scenario"], r["Cadence"], r["Seed"]) for r in fresh}
    if len(keys) != len(fresh):
        raise ValueError("Duplicate completed simulations")
    report(baseline + fresh, root, False)
    hrl, configs = import_project_modules(config, args.device)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    base = copy.deepcopy(vars(configs))
    start = time.monotonic()
    # A direct loop deliberately prevents overlap with another test simulation.
    for scenario in ("urgent", "burst_cluster"):
        for cadence in CADENCES:
            for seed in SEEDS:
                if (scenario, cadence, seed) in keys:
                    continue
                print(f"[START {len(fresh)+1}/50] {scenario} c{cadence:02d} seed{seed} device={args.device}", flush=True)
                save_json(root / "progress.json", {"New_Completed": len(fresh), "New_Total": 50,
                          "Cached_Baseline": 25, "Running": {"Scenario": scenario, "Cadence": cadence, "Seed": seed},
                          "Maximum_Simultaneous_Simulations": 1, "Elapsed_Seconds": time.monotonic()-start})
                row = run_case(hrl, configs, base, values, scenario, cadence, seed, root, args.device)
                verify_case(row, hashes)
                save_json(root / "completed" / f"{scenario}_c{cadence:02d}_s{seed}.json", row)
                fresh.append(row)
                write_csv(root / "new_results.csv", sort_rows(fresh))
                report(baseline + fresh, root, False)
                print(f"[DONE {len(fresh)}/50] {scenario} c{cadence:02d} s{seed}: OBJ={row['OBJ']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f}", flush=True)
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
    if len(fresh) != 50:
        raise RuntimeError("Incomplete new cases")
    for path, wanted in fingerprints.items():
        if sha256(path) != wanted:
            raise ValueError(f"Protected source changed: {path}")
    report(baseline + fresh, root, True)
    save_json(root / "progress.json", {"New_Completed": 50, "New_Total": 50,
              "Cached_Baseline": 25, "Running": None, "Maximum_Simultaneous_Simulations": 1,
              "Elapsed_Seconds": time.monotonic()-start})
    save_json(root / "verification.json", {"New_Simulations": 50, "Reused_Baseline": 25,
              "Total_Cases": 75, "STEP_Rows": 12000, "Maximum_Simultaneous_Simulations": 1,
              "Source_Data_Unchanged": True, "All_Checks_Passed": True})
    print(f"[COMPLETE] 75 cases, 12000 STEP records: {root}", flush=True)


if __name__ == "__main__":
    main()
