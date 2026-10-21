"""Evaluate only the new ep20 checkpoint against unchanged cached controls."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import hashlib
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
from analysis.run_mix_state33_comparison import verify_state_csv
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_state33_l1_200_vs_300 import save_json

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u200_n15_e4_ep5_state33_op1_l1_ent010_005.yml"
SOURCE = ROOT / "analysis_results/mix_state33_l1_ent_200_vs_300_3s5_20261020"
OUTPUT = ROOT / "analysis_results/ep20_e4_vs_previous_3s5_20261021"
SCENARIOS, SEEDS, METRICS = shared.SCENARIOS, shared.SEEDS, shared.METRICS
METHODS = {
    "ep20": "HRL new u200 epochs4 instance20",
    "old200": "HRL cached u200 epochs3 instance10",
    "old300": "HRL cached u300 epochs3 instance10",
    "slack0": "Slack<0 or no future machine work (cached)",
}
_hrl = _configs = _base = None


def canonical_row(source, method, path, origin):
    with patch.dict(shared.METHODS, METHODS):
        row = shared.canonical_row(source, method, path, origin)
    row.update(
        Training_Updates={"ep20": 200, "old200": 200, "old300": 300}.get(method, ""),
        Update_Epochs={"ep20": 4, "old200": 3, "old300": 3}.get(method, ""),
        Instance_Episodes={"ep20": 20, "old200": 10, "old300": 10}.get(method, ""),
        Manual_State_Dim=33 if method != "slack0" else "",
    )
    return row


def compatible_params_hash(path):
    """Only the four new validation CLI arguments may differ from this cache."""
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    added = (b"parser.add_argument('--hl_ppo_validation_scenarios'",
             b"parser.add_argument('--hl_ppo_validation_seeds'",
             b"parser.add_argument('--hl_ppo_validation_greedy_candidates'",
             b"parser.add_argument('--hl_ppo_validation_greedy_passes'")
    filtered = [line for line in lines if not line.startswith(added)]
    if len(lines) - len(filtered) != 4:
        raise ValueError("Expected exactly four standalone validation CLI additions")
    return hashlib.sha256(b"".join(filtered)).hexdigest()


def validate_training(values, metadata):
    expected = {
        "hl_ppo_updates": 200, "hl_ppo_num_envs": 15, "hl_ppo_max_parallel_envs": 15,
        "hl_ppo_update_epochs": 4, "hl_ppo_instance_episodes": 20,
        "hl_ppo_minibatch_size": 800, "hl_ppo_gamma": 1., "hl_ppo_gae_lambda": 1.,
        "hl_ppo_entropy_coef": .01, "hl_ppo_entropy_end": .005,
        "hl_ppo_lr": .00005, "hl_ppo_lr_end": .000025, "hl_ppo_value_coef": .05,
        "hl_obj_stability_coef": .5, "hl_obj_performance_coef": .5,
        "hl_stability_reward_coef": .005, "hl_buffer_penalty_coef": 0.,
        "hl_td_reward_coef": .125, "hl_mk_reward_coef": .125,
        "greedy_max_orders_per_release": 1, "greedy_swap_candidates": 0, "greedy_swap_passes": 0,
    }
    for key, expected_value in expected.items():
        if values.get(key) != expected_value:
            raise ValueError(f"Unexpected configuration: {key}")
        meta_key = "updates" if key == "hl_ppo_updates" else key
        if meta_key in metadata and float(metadata[meta_key]) != expected_value:
            raise ValueError(f"Training metadata mismatch: {key}")
    for key, wanted in {"hl_action_mode": "lower_methods", "greedy_buffer_selection": "min_slack",
                        "hl_env_scenario": "mixed_base_urgent_burst", "hl_td_signal_source": "agent_only",
                        "hl_td_credit_mode": "step_only"}.items():
        if values.get(key) != wanted:
            raise ValueError(f"Unexpected configuration: {key}")


def load_cached():
    path = SOURCE / "all_seed_results.csv"
    mapping = {"u200": "old200", "u300": "old300", "slack0": "slack0"}
    rows = [canonical_row(source, mapping[source["Method_Key"]], path, "cached_not_rerun")
            for source in read_csv(path) if source["Method_Key"] in mapping]
    keys = {(row["Method_Key"], row["Scenario"], int(row["Seed"])) for row in rows}
    expected = {(method, scenario, seed) for method in mapping.values()
                for scenario in SCENARIOS for seed in SEEDS}
    if keys != expected or len(rows) != 45:
        raise ValueError("Exactly 45 cached controls are required; never rerun them")
    return rows


def verify_row(row, hashes):
    shared.verify_row(row, hashes)
    if row["Method_Key"] != "ep20":
        return
    verify_state_csv(row["Output_Dir"])
    steps, _, executed, _ = inspect_run(row["Output_Dir"], 160, "ep20")
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer was not empty")
    audit = read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"] or any(int(r["Selected_Count"]) != 1 for r in audit):
        raise ValueError("Greedy selection did not release one minimum ordinary-slack job")


def preflight():
    import torch

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    weight = ROOT / values["hl_ppo_model_path"]
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    timing = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    metadata = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
    validate_training(values, metadata)
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 201)):
        raise ValueError("Incomplete training log")
    state = torch.load(weight, map_location="cpu", weights_only=True)
    if any(state[key].shape[1] != 33 for key in (
            "actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight")):
        raise ValueError("Expected a 33-state checkpoint")
    if state["policy_head.weight"].shape[0] != 3:
        raise ValueError("Expected three actions")
    train_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + instance
                   for slot in range(15) for instance in range(12)}
    if train_seeds.intersection(SEEDS):
        raise ValueError("Test seeds overlap training")
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    if historical["protocol"]["relocation"] != [50, 50] or historical["protocol"]["decision_interval"] != 1:
        raise ValueError("Cached test protocol differs")
    paths = [Path(__file__), CONFIG, weight, log, timing, SOURCE / "all_seed_results.csv",
             SOURCE / "manifest.json", Path(shared.__file__)]
    for name in (*CORE_FILES, values["ll_ppo_model_path"]):
        path = ROOT / name
        wanted = historical["inputs_sha256"].get(str(path), historical["inputs_sha256"].get(name))
        actual = compatible_params_hash(path) if name == "params.py" else sha256(path)
        if actual != wanted:
            raise ValueError(f"Historical simulation contract changed: {name}")
        paths.append(path)
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_row(row, hashes)
    return values, cached, hashes, {str(path): sha256(path) for path in paths}


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_new(values, scenario, seed, root):
    import hrl_orchestrator

    root = Path(root)
    key = f"ep20_{scenario}_s{seed}"
    print(f"[START] {key}", flush=True)
    run_root = configure(_configs, _base, values, scenario, "ep20", seed, root)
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
    _, counts, _, _ = inspect_run(output, 160, "ep20")
    audit_path = root / "selection_audits" / f"{key}.csv"
    write_csv(audit_path, audit)
    if not audit:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text("Time,Buffer_Before,Selected_Count,Selected_Job_IDs,Selected_Slacks,Selected_Positive\n",
                              encoding="utf-8")
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": "ep20", "Makespan": mk,
        "Tardiness": stats["total_tardiness"],
        "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "OBJ": stats["objective"], "Release_Count": stats["release_count"],
        "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Checkpoint_Path": str(ROOT / values["hl_ppo_model_path"]),
        "Selection_Audit_Path": str(audit_path),
        **{f"{action}_Count": counts[action] for action in ("HOLD", "PPO", "Greedy")},
    }
    row = canonical_row(source, "ep20", root / "new_model_results.csv", "new_simulation")
    save_json(root / "completed" / f"{key}.json", row)
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    return row


def report(rows, root):
    tables, summaries, differences, all_steps = [], [], [], []
    for scenario in SCENARIOS:
        local = []
        for method, label in METHODS.items():
            group = [r for r in rows if r["Scenario"] == scenario and r["Method_Key"] == method]
            if len(group) != 5 or {int(r["Seed"]) for r in group} != set(SEEDS):
                raise ValueError(f"Incomplete group: {scenario} {method}")
            summary = {"Scenario": scenario, "Method_Key": method, "Method": label}
            table = dict(summary)
            for key, column in METRICS.items():
                mean = statistics.fmean(float(r[key]) for r in group)
                std = statistics.pstdev(float(r[key]) for r in group)
                summary[key + "_Mean"], summary[key + "_Std"] = mean, std
                table[column] = f"{mean:.2f}({std:.2f})"
            local.append(table)
            summaries.append(summary)
            print({key: table[key] for key in ("Scenario", "Method_Key", "MK", "TD", "SC", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)
        tables.extend(local)
        write_csv(root / "tables" / f"{scenario}.csv", local)
        for seed in SEEDS:
            selected = {r["Method_Key"]: r for r in rows
                        if r["Scenario"] == scenario and int(r["Seed"]) == seed}
            for reference in ("old200", "old300", "slack0"):
                a, b = selected["ep20"], selected[reference]
                differences.append({
                    "Scenario": scenario, "Seed": seed, "Method_Key": "ep20", "Reference": reference,
                    "Method_OBJ": a["OBJ"], "Reference_OBJ": b["OBJ"],
                    "OBJ_Improvement_Pct": 100 * (1 - float(a["OBJ"]) / float(b["OBJ"])),
                    **{"Delta_" + key: float(a[key]) - float(b[key]) for key in METRICS},
                })
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
        all_steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"],
                          "Seed": row["Seed"], **step} for step in steps)
    fields = list(dict.fromkeys(key for row in all_steps for key in row))
    write_csv(root / "all_step_results.csv", [{key: row.get(key, "") for key in fields} for row in all_steps])
    write_csv(root / "comparison_table.csv", tables)
    write_csv(root / "summary_statistics.csv", summaries)
    write_csv(root / "paired_differences.csv", differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values, cached, hashes, fingerprints = preflight()
    print("[PREFLIGHT] Trained ep20 model; 45 verified cached controls; 15 new cases; HRL_MAIN, relocation 50x50.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    manifest = {
        "config_snapshot": values, "inputs_sha256": fingerprints, "environment_sha256": hashes,
        "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                     "new_simulations": 15, "cached_controls": 45, "device": "cpu", "plots": False,
                     "horizon": 160, "decision_interval": 1, "relocation": [50, 50],
                     "workers": args.workers, "torch_threads_per_worker": 1,
                     "action_counts": "requested STEP actions before terminal overrides",
                     "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
                     "params_compatibility": "Only four validation CLI additions differ; removal matches the exact historical SHA256.",
                     "limits": "New epochs4/instance20 differs in TWO training parameters from old u200. Test relocation50x50 differs from training/validation0x0. Parallel runtimes are not solver benchmarks."},
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old[key] != value for key, value in manifest.items()):
            raise ValueError("Input/protocol changes prevent resuming this directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "created_utc": datetime.now(timezone.utc).isoformat()})
    fresh, failures = [], []
    completed = root / "completed"
    for path in sorted(completed.glob("*.json")) if completed.exists() else []:
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_row(row, hashes)
        fresh.append(row)
    done = {(r["Scenario"], int(r["Seed"])) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate saved cases")
    jobs = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS if (scenario, seed) not in done]
    start = time.monotonic()
    write_csv(root / "all_seed_results.csv", fresh + cached)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        pending = {pool.submit(run_new, values, scenario, seed, root): f"{scenario}_s{seed}"
                   for scenario, seed in jobs}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not ready:
                print(f"[WAIT] done={len(fresh)}/15 errors={len(failures)} remaining={len(pending)} elapsed={time.monotonic()-start:.0f}s", flush=True)
            for future in ready:
                key = pending.pop(future)
                try:
                    row = future.result()
                    verify_row(row, hashes)
                    fresh.append(row)
                    fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"])))
                    write_csv(root / "new_model_results.csv", fresh)
                    write_csv(root / "all_seed_results.csv", fresh + cached)
                    print(f"[DONE {len(fresh)}/15] {key} OBJ={row['OBJ']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}", flush=True)
                except Exception:
                    failures.append({"Case": key, "Error": traceback.format_exc()})
                    save_json(root / "failures.json", failures)
                    print(f"[ERROR] {key}: {failures[-1]['Error']}", flush=True)
            save_json(root / "progress.json", {"verified": len(fresh), "total_new": 15,
                                               "errors": len(failures), "remaining": len(pending),
                                               "elapsed_seconds": time.monotonic() - start})
    if failures or len(fresh) != 15:
        raise RuntimeError(f"Completed {len(fresh)}/15; {len(failures)} failed checks/cases")
    for path, wanted in fingerprints.items():
        if sha256(path) != wanted:
            raise ValueError(f"Protected input changed: {path}")
    report(fresh + cached, root)
    save_json(root / "verification.json", {"new_simulations": 15, "cached_controls": 45,
                                           "inputs_unchanged": True, "all_checks_passed": True})
    print(f"[COMPLETE] 15 new, 45 cached; all checks passed: {root}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
