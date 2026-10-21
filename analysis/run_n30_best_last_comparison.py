"""Evaluate best-validation and last n30 checkpoints with cached paired controls."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import statistics
import sys
import time
import traceback
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_mix_state32_comparison as shared
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_mix_state33_comparison import verify_state_csv
from analysis.run_state33_l1_200_vs_300 import save_json

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u200_n15_e4_ep5_state33_op1_l1_ent010_005.yml"
SOURCE = ROOT / "analysis_results/ep20_e4_vs_state32_mch2_3s5_20261021/all_seed_results.csv"
CONTRACT = ROOT / "analysis_results/ep20_e4_vs_previous_3s5_20261021/manifest.json"
OUTPUT = ROOT / "analysis_results/n30_best_last_vs_state32_mch2_3s5_20261021"
SCENARIOS, SEEDS, METRICS = shared.SCENARIOS, shared.SEEDS, shared.METRICS
NEW_METHODS = ("last", "best_val")
CONTROLS = ("state32", "mch2", "slack0")
METHODS = {
    "last": "HRL n30 last (update 200)",
    "best_val": "HRL n30 best validation (update 180)",
    "state32": "HRL state32 (cached)",
    "mch2": "HRL original mch2 300x15 (cached)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, origin, update=""):
    with patch.dict(shared.METHODS, METHODS):
        row = shared.canonical_row(source, method, source_csv, origin)
    row.update(Checkpoint_Update=update,
               Training_Num_Envs=30 if method in NEW_METHODS else "",
               Update_Epochs=3 if method in NEW_METHODS else "",
               Instance_Episodes=20 if method in NEW_METHODS else "",
               Manual_State_Dim=33 if method in NEW_METHODS else "")
    return row


def load_cached():
    rows = [canonical_row(r, r["Method_Key"], SOURCE, "cached_not_rerun")
            for r in read_csv(SOURCE) if r["Method_Key"] in CONTROLS]
    actual = {(r["Method_Key"], r["Scenario"], int(r["Seed"])) for r in rows}
    expected = {(m, s, seed) for m in CONTROLS for s in SCENARIOS for seed in SEEDS}
    if len(rows) != 45 or actual != expected:
        raise ValueError("Expected exactly 45 cached controls; never rerun old cases")
    return rows


def verify_row(row, hashes):
    shared.verify_row(row, hashes)
    if row["Method_Key"] not in NEW_METHODS:
        return
    verify_state_csv(row["Output_Dir"])
    steps, _, executed, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer must be empty")
    audit = read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"] or any(int(r["Selected_Count"]) != 1 for r in audit):
        raise ValueError("Greedy must insert one minimum ordinary-slack job")


def preflight():
    import torch

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = dict(hl_ppo_updates=200, hl_ppo_num_envs=30, hl_ppo_max_parallel_envs=15,
                    hl_ppo_update_epochs=3, hl_ppo_instance_episodes=20,
                    hl_ppo_minibatch_size=1200, hl_ppo_gamma=1., hl_ppo_gae_lambda=1.,
                    hl_ppo_entropy_coef=.01, hl_ppo_entropy_end=.0075,
                    hl_obj_stability_coef=.5, hl_obj_performance_coef=.5,
                    greedy_max_orders_per_release=1, greedy_swap_candidates=0, greedy_swap_passes=0,
                    hl_action_mode="lower_methods", greedy_buffer_selection="min_slack")
    if any(values.get(k) != v for k, v in expected.items()):
        raise ValueError("Current YAML does not match the trained n30 experiment")
    name = values["hl_ppo_name"]
    directory = ROOT / "trained_weights/high_level"
    metadata_path = directory / f"{name}_checkpoints.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["Model_Name"] != name or metadata["Last"]["Update"] != 200:
        raise ValueError("Checkpoint provenance mismatch")
    best = metadata["Best_Validation"]
    if best["Update"] != 180 or best["Case_Count"] != 9:
        raise ValueError("Expected validation-best update 180, selected on nine held-out cases")
    log = ROOT / "train_log/high_level" / f"train_log_{name}.csv"
    val_log = log.with_name(f"val_log_{name}.csv")
    timing = log.with_name(f"time_{name}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 201)):
        raise ValueError("Incomplete training log")
    val_rows = read_csv(val_log)
    selected = min(val_rows, key=lambda r: float(r["OBJ"]))
    if int(selected["Update"]) != best["Update"]:
        raise ValueError("Best checkpoint differs from minimum validation OBJ")
    check_close(selected["OBJ"], best["OBJ"], "Best-validation OBJ")
    timing_values = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
    for key in ("hl_ppo_num_envs", "hl_ppo_max_parallel_envs", "hl_ppo_minibatch_size",
                "hl_ppo_instance_episodes", "hl_ppo_update_epochs", "hl_ppo_entropy_end"):
        check_close(timing_values[key], values[key], key)
    paths = [CONFIG, SOURCE, CONTRACT, metadata_path, log, val_log, timing, Path(__file__),
             Path(shared.__file__)]
    specifications = {}
    for method in NEW_METHODS:
        weight = directory / f"{name}_{method}.pth"
        state = torch.load(weight, map_location="cpu", weights_only=True)
        for key in ("actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight"):
            if state[key].shape[1] != 33:
                raise ValueError("Expected 33 manual features")
        if state["policy_head.weight"].shape[0] != 3:
            raise ValueError("Expected HOLD/PPO/Greedy actions")
        specifications[method] = {"checkpoint": str(weight),
                                  "update": 200 if method == "last" else int(best["Update"])}
        paths.append(weight)
    train_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + i
                   for slot in range(30) for i in range(12)}
    validation_seeds = set(values["hl_ppo_validation_seeds"])
    if (train_seeds | validation_seeds).intersection(SEEDS):
        raise ValueError("Test seeds overlap training or validation")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if contract["protocol"]["relocation"] != [50, 50] or contract["protocol"]["decision_interval"] != 1:
        raise ValueError("Cached test protocol mismatch")
    for name in (*CORE_FILES, values["ll_ppo_model_path"]):
        path = ROOT / name
        wanted = contract["inputs_sha256"].get(str(path), contract["inputs_sha256"].get(name))
        if sha256(path) != wanted:
            raise ValueError(f"Historical simulation contract changed: {name}")
        paths.append(path)
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_row(row, hashes)
    return values, specifications, cached, hashes, {str(p): sha256(p) for p in paths}


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_case(values, method, specification, scenario, seed, root):
    import hrl_orchestrator

    root = Path(root)
    key = f"{method}_{scenario}_s{seed}"
    print(f"[START] {key}", flush=True)
    local = {**values, "hl_ppo_model_path": specification["checkpoint"]}
    run_root = configure(_configs, _base, local, scenario, method, seed, root)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    audit = []
    console = root / "console" / f"{key}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         shared.audit_min_slack(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    _, requested, _, _ = inspect_run(output, 160, method)
    audit_path = root / "selection_audits" / f"{key}.csv"
    if audit:
        write_csv(audit_path, audit)
    else:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text("Time,Buffer_Before,Selected_Count,Selected_Job_IDs,Selected_Slacks,Selected_Positive\n",
                              encoding="utf-8")
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": method, "Makespan": mk,
        "Tardiness": stats["total_tardiness"],
        "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "OBJ": stats["objective"], "Release_Count": stats["release_count"],
        "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Checkpoint_Path": specification["checkpoint"], "Selection_Audit_Path": str(audit_path),
        **{f"{a}_Count": requested[a] for a in ("HOLD", "PPO", "Greedy")},
    }
    row = canonical_row(source, method, root / "new_model_results.csv", "new_simulation", specification["update"])
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    save_json(root / "completed" / f"{key}.json", row)
    return row


def report(rows, root):
    tables, summaries, paired, overview = [], [], [], []
    for scenario in (*SCENARIOS, "All"):
        groups = {m: [r for r in rows if r["Method_Key"] == m
                      and (scenario == "All" or r["Scenario"] == scenario)] for m in METHODS}
        local = []
        for method, group in groups.items():
            if len(group) != (15 if scenario == "All" else 5):
                raise ValueError(f"Incomplete report group: {scenario}/{method}")
            numeric = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            table = dict(numeric)
            for field, label in METRICS.items():
                mean = statistics.fmean(float(r[field]) for r in group)
                std = statistics.pstdev(float(r[field]) for r in group)
                numeric[field + "_Mean"], numeric[field + "_Std"] = mean, std
                table[label] = f"{mean:.2f}({std:.2f})"
            tables.append(table)
            summaries.append(numeric)
            local.append(table)
        write_csv(root / "tables" / f"{scenario}.csv", local)
        for method in NEW_METHODS:
            mean = statistics.fmean(float(r["OBJ"]) for r in groups[method])
            summary = {"Scenario": scenario, "Method_Key": method, "OBJ_Mean": mean}
            for reference in (m for m in METHODS if m != method):
                control = {(r["Scenario"], int(r["Seed"])): r for r in groups[reference]}
                deltas = []
                for row in groups[method]:
                    old = control[(row["Scenario"], int(row["Seed"]))]
                    deltas.append(float(row["OBJ"]) - float(old["OBJ"]))
                    if scenario != "All":
                        paired.append({"Scenario": scenario, "Seed": row["Seed"],
                                       "Method_Key": method, "Reference": reference,
                                       "New_OBJ": row["OBJ"], "Reference_OBJ": old["OBJ"],
                                       "OBJ_Change_Pct": 100 * (float(row["OBJ"]) / float(old["OBJ"]) - 1),
                                       **{"Delta_" + k: float(row[k]) - float(old[k]) for k in METRICS}})
                ref_mean = statistics.fmean(float(r["OBJ"]) for r in groups[reference])
                summary.update({reference + "_OBJ": ref_mean,
                                reference + "_Change_Pct": 100 * (mean / ref_mean - 1),
                                reference + "_Wins": sum(d < 0 for d in deltas),
                                reference + "_Cases": len(deltas)})
            overview.append(summary)
    write_csv(root / "comparison_table.csv", tables)
    write_csv(root / "summary_statistics.csv", summaries)
    write_csv(root / "paired_differences.csv", paired)
    overview_fields = list(dict.fromkeys(k for row in overview for k in row))
    write_csv(root / "objective_comparison.csv",
              [{k: row.get(k, "") for k in overview_fields} for row in overview])
    all_steps = []
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
        all_steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"],
                          "Seed": row["Seed"], **step} for step in steps)
    fields = list(dict.fromkeys(key for row in all_steps for key in row))
    write_csv(root / "all_step_results.csv", [{k: r.get(k, "") for k in fields} for r in all_steps])
    print(json.dumps(overview, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values, specs, cached, hashes, fingerprints = preflight()
    print("[PREFLIGHT] Last200 + best180; 30 new cases; 45 cached controls; HRL_MAIN, relocation50x50.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    manifest = {
        "config_snapshot": values, "checkpoints": specs, "inputs_sha256": fingerprints,
        "environment_sha256": hashes,
        "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                     "new_simulations": 30, "cached_controls": 45, "device": "cpu", "plots": False,
                     "horizon": 160, "decision_interval": 1, "relocation": [50, 50],
                     "workers": args.workers, "torch_threads_per_worker": 1,
                     "action_counts": "requested STEP actions before terminal overrides",
                     "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
                     "std": "population standard deviation, consistent with cached reports",
                     "limits": "Test relocation50x50 differs from training/validation0x0. Historical controls are full-method comparisons, not isolated ablations. Parallel runtimes are not solver benchmarks."},
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old[k] != v for k, v in manifest.items()):
            raise ValueError("Input/protocol changes prevent resuming")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "created_utc": datetime.now(timezone.utc).isoformat()})
    fresh = []
    for path in sorted((root / "completed").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_row(row, hashes)
        fresh.append(row)
    done = {(r["Method_Key"], r["Scenario"], int(r["Seed"])) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate saved cases")
    jobs = [(m, s, seed) for s in SCENARIOS for seed in SEEDS for m in NEW_METHODS
            if (m, s, seed) not in done]
    failures, start = [], time.monotonic()
    write_csv(root / "all_seed_results.csv", fresh + cached)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        pending = {pool.submit(run_case, values, m, specs[m], s, seed, root): f"{m}_{s}_s{seed}"
                   for m, s, seed in jobs}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not ready:
                print(f"[WAIT] verified={len(fresh)}/30 errors={len(failures)} remaining={len(pending)} elapsed={time.monotonic()-start:.0f}s", flush=True)
            for future in ready:
                key = pending.pop(future)
                try:
                    row = future.result()
                    verify_row(row, hashes)
                    fresh.append(row)
                    fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"]), NEW_METHODS.index(r["Method_Key"])))
                    write_csv(root / "new_model_results.csv", fresh)
                    write_csv(root / "all_seed_results.csv", fresh + cached)
                    print(f"[DONE {len(fresh)}/30] {key} OBJ={row['OBJ']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}", flush=True)
                except Exception:
                    failures.append({"Case": key, "Error": traceback.format_exc()})
                    save_json(root / "failures.json", failures)
                    print(f"[ERROR] {key}: {failures[-1]['Error']}", flush=True)
            save_json(root / "progress.json", {"verified": len(fresh), "total_new": 30,
                                               "errors": len(failures), "remaining": len(pending),
                                               "elapsed_seconds": time.monotonic() - start})
    if failures or len(fresh) != 30:
        raise RuntimeError(f"Completed {len(fresh)}/30; failures={len(failures)}")
    for path, wanted in fingerprints.items():
        if sha256(path) != wanted:
            raise ValueError(f"Protected input changed: {path}")
    report(fresh + cached, root)
    save_json(root / "verification.json", {"new_simulations": 30, "cached_controls": 45,
                                           "inputs_unchanged": True, "all_checks_passed": True})
    print(f"[COMPLETE] 30 new + 45 cached; all checks passed: {root}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
