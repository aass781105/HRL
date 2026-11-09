"""Test the log-count state34 checkpoint with read-only paired controls."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
import copy
import csv
from datetime import datetime, timezone
import json
import math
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
from analysis import run_n30_best_last_comparison as reports
from analysis import run_state34_tail5_comparison as previous
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_state33_l1_200_vs_300 import save_json

CONFIG = ROOT / "yaml_config/CIIE0505.yml"
SOURCE = ROOT / "analysis_results/state34_tail5_vs_state33_state32_mch2_3s5_20261022/all_seed_results.csv"
OUTPUT = ROOT / "analysis_results/tailcount300_3s5_20261023"
SCENARIOS, SEEDS = shared.SCENARIOS, shared.SEEDS
METHOD = "tailcount300"
NEW_METHODS = (METHOD,)
CACHED_MAP = {
    "tail5_best": "tailratio_best", "tail5_last": "tailratio_last",
    "state32": "state32", "mch2": "mch2", "slack0": "slack0",
}
METHODS = {
    METHOD: "HRL state34 log count, update 300",
    "tailratio_best": "HRL state34 ratio, best update 180 (cached)",
    "tailratio_last": "HRL state34 ratio, last update 200 (cached)",
    "state32": "HRL state32 (cached)",
    "mch2": "HRL original mch2 300x15 (cached)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
SCHEMA = "state34_tail_negative_log_count_v1"
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, origin):
    with patch.dict(shared.METHODS, METHODS):
        row = shared.canonical_row(source, method, source_csv, origin)
    current = method == METHOD
    row.update(
        Checkpoint_Update=300 if current else source.get("Checkpoint_Update", ""),
        Training_Num_Envs=21 if current else source.get("Training_Num_Envs", ""),
        Manual_State_Dim=34 if current else source.get("Manual_State_Dim", ""),
        Manual_State_Schema=SCHEMA if current else source.get("Manual_State_Schema", "historical"),
        Greedy_Buffer_Selection="negative_tail_slack" if current else source.get("Greedy_Buffer_Selection", "historical"),
        Greedy_Max_Orders_Per_Release=5 if current else source.get("Greedy_Max_Orders_Per_Release", ""),
    )
    return row


def load_cached():
    rows = [canonical_row(r, CACHED_MAP[r["Method_Key"]], SOURCE, "cached_not_rerun")
            for r in read_csv(SOURCE) if r["Method_Key"] in CACHED_MAP]
    expected = {(m, sc, seed) for m in CACHED_MAP.values() for sc in SCENARIOS for seed in SEEDS}
    actual = {(r["Method_Key"], r["Scenario"], r["Seed"]) for r in rows}
    if len(rows) != 75 or actual != expected:
        raise ValueError("Expected 75 distinct historical controls; never rerun them")
    return rows


def validate_tail_observation(raw, observed, step):
    count = float(raw["Raw_Buffer_Tail_NegSlack_Count"])
    size = int(float(raw["Raw_Buffer_Count"]))
    total = float(raw["Raw_Buffer_Tail_NegSlack_Sum"])
    if not count.is_integer() or not 0 <= count <= size or total < 0.:
        raise ValueError("Invalid negative-tail count or total")
    if (count == 0) != (total == 0.):
        raise ValueError("Strictly negative count and deficit must agree")
    pairs = (
        (observed["Log_Buffer_Tail_NegSlack_Count"], math.log1p(count)),
        (50. * float(observed["Norm_Buffer_Tail_NegSlack_Sum"]), total),
        (step["Buffer_Tail_NegSlack_Count"], count),
        (step["Buffer_Tail_NegSlack_Sum"], total),
        (step["Tail_Slack_Reference_Time"], raw["Raw_Tail_Slack_Reference_Time"]),
    )
    for actual, expected in pairs:
        if not math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=5e-4):
            raise ValueError("Raw/policy/STEP log-count feature mismatch")
    available = int(step["Greedy_Available"])
    if available != int(count > 0.) or (int(step["Action_Requested"]) == 2 and not available):
        raise ValueError("Greedy mask differs from negative-tail candidate count")


def verify_state_csv(output):
    shared.verify_arrival_states(output)
    raw = [r for r in read_csv(unique_file(output, "_raw_state.csv")) if r["Event_ID"].isdigit()]
    observed = [r for r in read_csv(unique_file(output, "_agent_state.csv")) if r["Event_ID"].isdigit()]
    steps, _, _, _ = inspect_run(output, 160, METHOD)
    if len(raw) != 160 or len(observed) != 160:
        raise ValueError("Missing log-count state observations")
    columns = list(observed[0])
    if columns.index("Baseline_Step_TD") - 5 != 34 or any("OP1" in key for key in columns):
        raise ValueError("Expected 34 policy inputs without OP1")
    for a, b, step in zip(raw, observed, steps):
        if not (a["Event_ID"] == b["Event_ID"] == step["Event_ID"]):
            raise ValueError("Misaligned event/state rows")
        validate_tail_observation(a, b, step)


def verify_row(row, hashes):
    shared.verify_row(row, hashes)
    if row["Method_Key"] != METHOD:
        return
    verify_state_csv(row["Output_Dir"])
    steps, _, executed, _ = inspect_run(row["Output_Dir"], 160, METHOD)
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer was not cleared")
    check_close(row["Makespan"], steps[-1]["Makespan"], "Final MK")
    check_close(row["Tardiness"], steps[-1]["Total_Tardiness"], "Final TD")
    check_close(row["OBJ"], steps[-1]["OBJ"], "Final OBJ")
    audit = read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"]:
        raise ValueError("Missing Greedy admission audit")
    for record in audit:
        selected = int(record["Selected_Count"])
        if selected != min(5, int(record["Negative_Count"])) or not 1 <= selected <= 5:
            raise ValueError("Greedy batch size differs from admission rule")
        pairs = list(zip(json.loads(record["Tail_Slacks"]), json.loads(record["Buffer_Job_IDs"])))
        expected = sorted((p for p in pairs if p[0] < 0.), key=lambda p: p[0])[:5]
        if json.loads(record["Selected_Job_IDs"]) != [jid for _, jid in expected]:
            raise ValueError("Greedy rank/cutoff mismatch")
        step = next(r for r in steps if math.isclose(float(r["Time"]), float(record["Time"]), abs_tol=1e-5))
        if int(step["Action_Executed"]) != 2 or int(step["Buffer_Tail_NegSlack_Count"]) != int(record["Negative_Count"]):
            raise ValueError("Admission audit differs from pre-action state")


def preflight():
    import torch
    from model.hl_gate_state import HL_GATE_STATE_DIM, HL_GATE_STATE_SCHEMA

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = dict(hl_ppo_updates=300, hl_ppo_num_envs=21, hl_ppo_max_parallel_envs=11,
                    hl_ppo_update_epochs=4, hl_ppo_instance_episodes=20, hl_ppo_minibatch_size=840,
                    hl_ppo_gamma=1., hl_ppo_gae_lambda=1., hl_obj_stability_coef=.5,
                    hl_obj_performance_coef=.5, hl_action_mode="lower_methods",
                    greedy_buffer_selection="negative_tail_slack", greedy_max_orders_per_release=5,
                    greedy_swap_candidates=0, greedy_swap_passes=0, low=1, high=99)
    if any(values.get(k) != v for k, v in expected.items()):
        raise ValueError("YAML differs from the completed log-count training")
    if HL_GATE_STATE_DIM != 34 or HL_GATE_STATE_SCHEMA != SCHEMA:
        raise ValueError("Runtime state schema differs from checkpoint")
    name = values["hl_ppo_name"]
    directory = ROOT / "trained_weights/high_level"
    meta_path = directory / f"{name}_checkpoints.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    context, best = metadata["Context"], metadata["Best_Validation"]
    if (metadata["Model_Name"] != name or best["Update"] != 300
            or metadata["Last"]["Update"] != 300 or best["Case_Count"] != 9
            or context["Manual_State_Schema"] != SCHEMA
            or context["Greedy_Buffer_Selection"] != "negative_tail_slack"
            or context["Greedy_Max_Orders_Per_Release"] != 5):
        raise ValueError("Checkpoint provenance mismatch")
    weights = [directory / f"{name}{suffix}.pth" for suffix in ("_best_val", "_last", "")]
    states = [torch.load(path, map_location="cpu", weights_only=True) for path in weights]
    for state in states[1:]:
        if states[0].keys() != state.keys() or any(not torch.equal(states[0][k], state[k]) for k in state):
            raise ValueError("Best, last, and legacy weights no longer match")
    for key in ("actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight"):
        if states[0][key].shape[1] != 34:
            raise ValueError("Expected 34 manual features")
    if states[0]["policy_head.weight"].shape[0] != 3:
        raise ValueError("Expected HOLD/PPO/Greedy actions")
    log = ROOT / "train_log/high_level" / f"train_log_{name}.csv"
    val_log, timing = log.with_name(f"val_log_{name}.csv"), log.with_name(f"time_{name}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 301)):
        raise ValueError("Incomplete training log")
    selected = min(read_csv(val_log), key=lambda r: float(r["OBJ"]))
    if int(selected["Update"]) != 300:
        raise ValueError("Best checkpoint differs from validation log")
    check_close(selected["OBJ"], best["OBJ"], "Best validation OBJ")
    train_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + instance
                   for slot in range(21) for instance in range(17)}
    if (train_seeds | set(values["hl_ppo_validation_seeds"])).intersection(SEEDS):
        raise ValueError("Test seeds overlap training/validation")
    contract_path = SOURCE.with_name("manifest.json")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract["protocol"]["relocation"] != [50, 50] or contract["protocol"]["decision_interval"] != 1:
        raise ValueError("Historical evaluation protocol differs")
    old_values = contract["config_snapshot"]
    permitted = {"hl_ppo_name", "hl_ppo_model_path", "hl_ppo_updates", "hl_ppo_num_envs",
                 "hl_ppo_max_parallel_envs", "hl_ppo_update_epochs", "hl_ppo_minibatch_size"}
    differences = {k for k in values.keys() | old_values.keys() if values.get(k) != old_values.get(k)}
    if differences - permitted:
        raise ValueError(f"Unexplained configuration differences: {differences - permitted}")
    paths = [CONFIG, SOURCE, contract_path, meta_path, log, val_log, timing, *weights,
             ROOT / values["ll_ppo_model_path"], Path(__file__), Path(previous.__file__),
             Path(shared.__file__), Path(reports.__file__)]
    # Observation/CSV changes are intentional; solver and environment must match.
    changed_by_design = {"hrl_main.py", "model/hl_gate_state.py", "params.py"}
    for filename in CORE_FILES:
        path = ROOT / filename
        wanted = contract["inputs_sha256"].get(str(path), contract["inputs_sha256"].get(filename))
        if wanted is None or (sha256(path) != wanted and filename not in changed_by_design):
            raise ValueError(f"Unexplained simulation code difference: {filename}")
        paths.append(path)
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_row(row, hashes)
        paths.extend([unique_file(row["Output_Dir"], "_env_jobs.csv"),
                      unique_file(row["Output_Dir"], "_ppo_release_log.csv")])
    return values, str(weights[0]), cached, hashes, {str(p): sha256(p) for p in paths}


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_case(values, checkpoint, scenario, seed, root):
    import hrl_orchestrator

    key = f"{METHOD}_{scenario}_s{seed}"
    print(f"[START] {key}", flush=True)
    local = {**values, "hl_ppo_model_path": checkpoint}
    run_root = configure(_configs, _base, local, scenario, METHOD, seed, root)
    apply_test_relocation(_configs, 50, 50)
    audit = []
    console = root / "console" / f"{key}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         previous.audit_tail5(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    _, requested, _, _ = inspect_run(output, 160, METHOD)
    audit_path = root / "selection_audits" / f"{key}.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=previous.AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit)
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": METHOD, "Makespan": mk,
        "Tardiness": stats["total_tardiness"],
        "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "OBJ": stats["objective"], "Release_Count": stats["release_count"],
        "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Checkpoint_Path": checkpoint, "Selection_Audit_Path": str(audit_path),
        **{f"{action}_Count": requested[action] for action in ("HOLD", "PPO", "Greedy")},
    }
    row = canonical_row(source, METHOD, root / "new_model_results.csv", "new_simulation")
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    save_json(root / "completed" / f"{key}.json", row)
    return row


def report(rows, root):
    with patch.object(reports, "METHODS", METHODS), patch.object(reports, "NEW_METHODS", NEW_METHODS):
        reports.report(rows, root)
    per_seed = []
    for seed in SEEDS:
        for method in METHODS:
            group = [r for r in rows if r["Seed"] == seed and r["Method_Key"] == method]
            if len(group) != 3:
                raise ValueError("Incomplete three-scenario seed average")
            per_seed.append({"Seed": seed, "Method_Key": method, "Method": METHODS[method],
                             **{key: statistics.fmean(float(r[key]) for r in group)
                                for key in shared.METRICS}})
    write_csv(root / "per_seed_three_scenarios.csv", per_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values, checkpoint, cached, hashes, fingerprints = preflight()
    print("[PREFLIGHT] log-count state34 best=last=300; 15 new + 75 cached; HRL_MAIN, relocation50x50.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    if not root.is_relative_to(ROOT / "analysis_results"):
        raise ValueError("Output must remain inside workspace analysis_results")
    manifest = {
        "config_snapshot": values, "checkpoint": checkpoint, "inputs_sha256": fingerprints,
        "environment_sha256": hashes,
        "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                     "new_simulations": 15, "cached_controls": 75, "device": "cpu", "plots": False,
                     "horizon": 160, "decision_interval": 1, "relocation": [50, 50],
                     "workers": args.workers, "torch_threads_per_worker": 1,
                     "state_schema": SCHEMA, "upper_action_selection": "argmax after masking",
                     "greedy": "strict negative earliest-tail slack, stable ascending, max five",
                     "action_counts": "requested STEP actions before terminal overrides",
                     "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
                     "std": "population standard deviation",
                     "limits": "Test relocation50x50 differs from validation0x0. Not an isolated state ablation; training settings also changed. Parallel runtimes are not solver benchmarks."},
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in manifest.items()):
            raise ValueError("Inputs/protocol changed; cannot resume")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "created_utc": datetime.now(timezone.utc).isoformat()})
    fresh = []
    for path in sorted((root / "completed").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_row(row, hashes)
        fresh.append(row)
    done = {(r["Scenario"], r["Seed"]) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate completed cases")
    jobs = [(sc, seed) for sc in SCENARIOS for seed in SEEDS if (sc, seed) not in done]
    failures, start = [], time.monotonic()
    write_csv(root / "all_seed_results.csv", fresh + cached)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        pending = {pool.submit(run_case, values, checkpoint, sc, seed, root): f"{sc}_s{seed}"
                   for sc, seed in jobs}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not ready:
                print(f"[WAIT] verified={len(fresh)}/15 errors={len(failures)} remaining={len(pending)} elapsed={time.monotonic()-start:.0f}s", flush=True)
            for future in ready:
                key = pending.pop(future)
                try:
                    row = future.result()
                    verify_row(row, hashes)
                    fresh.append(row)
                    fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), r["Seed"]))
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
        raise RuntimeError(f"Verified {len(fresh)}/15; failures={len(failures)}")
    for path, wanted in fingerprints.items():
        if sha256(path) != wanted:
            raise ValueError(f"Protected input changed: {path}")
    report(fresh + cached, root)
    save_json(root / "verification.json", {"new_simulations": 15, "cached_controls": 75,
                                           "inputs_unchanged": True, "all_checks_passed": True})
    print(f"[COMPLETE] 15 new + 75 cached; all checks passed: {root}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
