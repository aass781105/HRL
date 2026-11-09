"""Evaluate state34 tail-negative-five checkpoints; never rerun cached controls."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager, redirect_stdout
import copy
import csv
from datetime import datetime, timezone
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_mix_state32_comparison as shared
from analysis import run_n30_best_last_comparison as prior
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure
from analysis.run_state33_l1_200_vs_300 import save_json

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u200_n30_p15_state34_tailneg_g5_mask.yml"
SOURCE = ROOT / "analysis_results/n30_best_last_vs_state32_mch2_3s5_20261021/all_seed_results.csv"
OUTPUT = ROOT / "analysis_results/state34_tail5_vs_state33_state32_mch2_3s5_20261022"
SCENARIOS, SEEDS = shared.SCENARIOS, shared.SEEDS
NEW_METHODS = ("tail5_last", "tail5_best")
CACHED_MAP = {"last": "op1_last", "best_val": "op1_best",
              "state32": "state32", "mch2": "mch2", "slack0": "slack0"}
METHODS = {
    "tail5_last": "HRL state34 tail5 last",
    "tail5_best": "HRL state34 tail5 best validation",
    "op1_last": "HRL state33 OP1 n30 last (cached)",
    "op1_best": "HRL state33 OP1 n30 best validation (cached)",
    "state32": "HRL state32 (cached)",
    "mch2": "HRL original mch2 300x15 (cached)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
AUDIT_FIELDS = ["Time", "Reference_Time", "Buffer_Count", "Negative_Count",
                "Buffer_Job_IDs", "Tail_Slacks", "Selected_Count",
                "Selected_Job_IDs", "Selected_Slacks"]
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, origin, update=""):
    with patch.dict(shared.METHODS, METHODS):
        row = shared.canonical_row(source, method, source_csv, origin)
    row.update(
        Checkpoint_Update=update or source.get("Checkpoint_Update", ""),
        Training_Num_Envs=30 if method in NEW_METHODS else source.get("Training_Num_Envs", ""),
        Manual_State_Dim=34 if method in NEW_METHODS else source.get("Manual_State_Dim", ""),
        Greedy_Buffer_Selection="negative_tail_slack" if method in NEW_METHODS else "historical",
        Greedy_Max_Orders_Per_Release=5 if method in NEW_METHODS else "",
    )
    return row


def load_cached():
    rows = [canonical_row(row, CACHED_MAP[row["Method_Key"]], SOURCE, "cached_not_rerun")
            for row in read_csv(SOURCE) if row["Method_Key"] in CACHED_MAP]
    keys = {(r["Method_Key"], r["Scenario"], int(r["Seed"])) for r in rows}
    expected = {(m, s, seed) for m in CACHED_MAP.values() for s in SCENARIOS for seed in SEEDS}
    if len(rows) != 75 or keys != expected:
        raise ValueError("Expected 75 distinct cached cases; do not rerun missing controls")
    return rows


def tail_candidates(orch, t):
    finite = [float(value) for value in orch.machine_free_time if math.isfinite(float(value))]
    reference = max(float(t), min(finite)) if finite else float(t)
    ranked = []
    for job in orch.buffer:
        meta = job.meta or {}
        work = float(meta.get("total_proc_time", 0.) or 0.)
        if work <= 0.:
            work = sum(float(getattr(op, "avg_proc_time", 0.) or 0.) for op in job.operations)
        slack = float(meta.get("due_date", reference)) - reference - max(0., work)
        ranked.append((slack, int(job.job_id)))
    selected = sorted((pair for pair in ranked if pair[0] < 0.), key=lambda pair: pair[0])[:5]
    return reference, ranked, selected


@contextmanager
def audit_tail5(cls, rows):
    original = cls.event_release_and_reschedule

    def release(orch, t, *args, **kwargs):
        if kwargs.get("lower_method") != "greedy_insertion":
            return original(orch, t, *args, **kwargs)
        reference, ranked, selected = tail_candidates(orch, t)
        expected = [jid for _, jid in selected]
        if not expected:
            raise ValueError("Masked Greedy must never execute with no eligible candidates")
        retained = [int(j.job_id) for j in orch.buffer if int(j.job_id) not in expected]
        result = original(orch, t, *args, **kwargs)
        if result["released_job_ids"] != expected or [int(j.job_id) for j in orch.buffer] != retained:
            raise ValueError("Greedy admission/retained buffer differs from strict negative-tail top five")
        rows.append(dict(zip(AUDIT_FIELDS, [
            float(t), reference, len(ranked), sum(s < 0. for s, _ in ranked),
            json.dumps([jid for _, jid in ranked]), json.dumps([s for s, _ in ranked]),
            len(selected), json.dumps(expected), json.dumps([s for s, _ in selected]),
        ])))
        return result

    with patch.object(cls, "event_release_and_reschedule", release):
        yield


def verify_state_csv(output):
    shared.verify_arrival_states(output)
    raw = [r for r in read_csv(unique_file(output, "_raw_state.csv")) if r["Event_ID"].isdigit()]
    observed = [r for r in read_csv(unique_file(output, "_agent_state.csv")) if r["Event_ID"].isdigit()]
    steps, _, _, _ = inspect_run(output, 160, "tail5")
    if len(raw) != 160 or len(observed) != 160:
        raise ValueError("Missing state34 observations")
    columns = list(observed[0])
    if columns.index("Baseline_Step_TD") - 5 != 34 or any("OP1" in key for key in columns):
        raise ValueError("Expected 34 policy columns, without OP1")
    for a, b, step in zip(raw, observed, steps):
        ratio, total = float(a["Raw_Buffer_Tail_NegSlack_Ratio"]), float(a["Raw_Buffer_Tail_NegSlack_Sum"])
        count = int(float(a["Raw_Buffer_Count"]))
        if not 0. <= ratio <= 1. or total < 0. or (count == 0 and (ratio or total)):
            raise ValueError("Invalid all-buffer tail urgency")
        for actual, expected in (
            (b["Buffer_Tail_NegSlack_Ratio"], ratio),
            (50. * float(b["Norm_Buffer_Tail_NegSlack_Sum"]), total),
            (step["Buffer_Tail_NegSlack_Ratio"], ratio),
            (step["Buffer_Tail_NegSlack_Sum"], total),
            (step["Tail_Slack_Reference_Time"], a["Raw_Tail_Slack_Reference_Time"]),
        ):
            if not math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=5e-4):
                raise ValueError("Raw/policy/STEP tail state mismatch")
        available = int(step["Greedy_Available"])
        if available != int(ratio > 0.) or (int(step["Action_Requested"]) == 2 and not available):
            raise ValueError("Action mask inconsistent with negative-tail candidates")


def verify_row(row, hashes):
    shared.verify_row(row, hashes)
    if row["Method_Key"] not in NEW_METHODS:
        return
    verify_state_csv(row["Output_Dir"])
    steps, _, executed, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
    if int(steps[-1]["Buffer_Jobs_After"]):
        raise ValueError("Terminal buffer must be empty")
    audit = read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"]:
        raise ValueError("Missing Greedy admission audit")
    for record in audit:
        selected = int(record["Selected_Count"])
        if selected != min(5, int(record["Negative_Count"])) or not 1 <= selected <= 5:
            raise ValueError("Greedy batch-size mismatch")
        pairs = list(zip(json.loads(record["Tail_Slacks"]), json.loads(record["Buffer_Job_IDs"])))
        expected = sorted((pair for pair in pairs if pair[0] < 0.), key=lambda pair: pair[0])[:5]
        if json.loads(record["Selected_Job_IDs"]) != [jid for _, jid in expected]:
            raise ValueError("Greedy rank/cutoff mismatch")
        step = next(r for r in steps if math.isclose(float(r["Time"]), float(record["Time"]), abs_tol=1e-5))
        if int(step["Action_Executed"]) != 2:
            raise ValueError("Audit does not correspond to executed Greedy")


def preflight():
    import torch

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = dict(hl_ppo_updates=200, hl_ppo_num_envs=30, hl_ppo_max_parallel_envs=15,
                    hl_ppo_update_epochs=3, hl_ppo_instance_episodes=20, hl_ppo_minibatch_size=1200,
                    hl_ppo_gamma=1., hl_ppo_gae_lambda=1., hl_obj_stability_coef=.5,
                    hl_obj_performance_coef=.5, hl_action_mode="lower_methods",
                    greedy_buffer_selection="negative_tail_slack", greedy_max_orders_per_release=5,
                    greedy_swap_candidates=0, greedy_swap_passes=0, low=1, high=99)
    if any(values.get(k) != v for k, v in expected.items()):
        raise ValueError("YAML differs from the trained state34 tail5 experiment")
    name = values["hl_ppo_name"]
    directory = ROOT / "trained_weights/high_level"
    metadata_path = directory / f"{name}_checkpoints.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    best = metadata["Best_Validation"]
    context = metadata["Context"]
    if (metadata["Model_Name"] != name or metadata["Last"]["Update"] != 200
            or best["Case_Count"] != 9 or context["Manual_State_Dim"] != 34
            or context["Greedy_Buffer_Selection"] != "negative_tail_slack"
            or context["Greedy_Max_Orders_Per_Release"] != 5):
        raise ValueError("Checkpoint provenance mismatch")
    log = ROOT / "train_log/high_level" / f"train_log_{name}.csv"
    val_log, timing = log.with_name(f"val_log_{name}.csv"), log.with_name(f"time_{name}.txt")
    if [int(r["Update"]) for r in read_csv(log)] != list(range(1, 201)):
        raise ValueError("Incomplete training")
    chosen = min(read_csv(val_log), key=lambda r: float(r["OBJ"]))
    if int(chosen["Update"]) != int(best["Update"]):
        raise ValueError("Best checkpoint differs from validation log")
    check_close(chosen["OBJ"], best["OBJ"], "Best validation OBJ")
    training_seeds = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + instance
                      for slot in range(30) for instance in range(12)}
    if (training_seeds | set(values["hl_ppo_validation_seeds"])).intersection(SEEDS):
        raise ValueError("Test seeds overlap training or validation")
    paths = [CONFIG, SOURCE, SOURCE.with_name("manifest.json"), metadata_path, log, val_log, timing,
             Path(__file__), Path(shared.__file__), Path(prior.__file__)]
    specs = {}
    for method, suffix, update in (("tail5_last", "last", 200),
                                   ("tail5_best", "best_val", int(best["Update"]))):
        weight = directory / f"{name}_{suffix}.pth"
        state = torch.load(weight, map_location="cpu", weights_only=True)
        if any(state[key].shape[1] != 34 for key in (
                "actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight")):
            raise ValueError("Expected a 34-feature upper checkpoint")
        if state["policy_head.weight"].shape[0] != 3:
            raise ValueError("Expected HOLD/PPO/Greedy")
        specs[method] = {"checkpoint": str(weight), "update": update}
        paths.append(weight)
    paths.append(ROOT / values["hl_ppo_model_path"])
    contract = json.loads(SOURCE.with_name("manifest.json").read_text(encoding="utf-8"))
    if contract["protocol"]["relocation"] != [50, 50] or contract["protocol"]["decision_interval"] != 1:
        raise ValueError("Historical test protocol mismatch")
    changed_by_design = {"hrl_main.py", "hl_gate_env.py", "hrl_orchestrator.py",
                         "model/hl_gate_state.py", "params.py"}
    for filename in (*CORE_FILES, values["ll_ppo_model_path"]):
        path = ROOT / filename
        old_hash = contract["inputs_sha256"].get(str(path), contract["inputs_sha256"].get(filename))
        if filename not in changed_by_design and sha256(path) != old_hash:
            raise ValueError(f"Lower solver, scenario or KPI contract changed: {filename}")
        paths.append(path)
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_row(row, hashes)
        paths.extend([unique_file(row["Output_Dir"], "_env_jobs.csv"),
                      unique_file(row["Output_Dir"], "_ppo_release_log.csv")])
    return values, specs, cached, hashes, {str(path): sha256(path) for path in paths}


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
    audit = []
    console = root / "console" / f"{key}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         audit_tail5(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    _, requested, _, _ = inspect_run(output, 160, method)
    audit_path = root / "selection_audits" / f"{key}.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit)
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": method, "Makespan": mk,
        "Tardiness": stats["total_tardiness"],
        "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
        "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
        "OBJ": stats["objective"], "Release_Count": stats["release_count"],
        "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
        "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
        "Checkpoint_Path": specification["checkpoint"], "Selection_Audit_Path": str(audit_path),
        **{f"{action}_Count": requested[action] for action in ("HOLD", "PPO", "Greedy")},
    }
    row = canonical_row(source, method, root / "new_model_results.csv", "new_simulation", specification["update"])
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    save_json(root / "completed" / f"{key}.json", row)
    return row


def report(rows, root):
    # Reuse the established mean/std, paired-difference, and all-event reports.
    with patch.object(prior, "METHODS", METHODS), patch.object(prior, "NEW_METHODS", NEW_METHODS):
        prior.report(rows, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values, specs, cached, hashes, fingerprints = preflight()
    print(f"[PREFLIGHT] state34 last200 + best{specs['tail5_best']['update']}; 30 new + 75 cached; relocation50x50.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    if not root.is_relative_to(ROOT / "analysis_results"):
        raise ValueError("Output must stay in this workspace's analysis_results")
    manifest = {
        "config_snapshot": values, "checkpoints": specs, "inputs_sha256": fingerprints,
        "environment_sha256": hashes,
        "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                     "new_simulations": 30, "cached_controls": 75, "device": "cpu", "plots": False,
                     "horizon": 160, "decision_interval": 1, "relocation": [50, 50],
                     "workers": args.workers, "torch_threads_per_worker": 1,
                     "greedy": "stable ascending strictly-negative earliest-tail slack; max five; invalid action masked",
                     "state": "34 inputs; no OP1; all-buffer negative-tail ratio and total",
                     "action_counts": "requested STEP actions before terminal overrides",
                     "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
                     "std": "population standard deviation",
                     "limits": "Formal test relocation50x50 differs from training/validation0x0. Historical controls are full-method comparisons, not isolated ablations. Parallel runtimes are not solver benchmarks."},
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old.get(key) != value for key, value in manifest.items()):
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
    save_json(root / "verification.json", {"new_simulations": 30, "cached_controls": 75,
                                           "inputs_unchanged": True, "all_checks_passed": True})
    print(f"[COMPLETE] 30 new + 75 cached; all checks passed: {root}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
