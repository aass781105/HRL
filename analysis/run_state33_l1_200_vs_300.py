"""Paired evaluation of the completed lambda-1 OP1 models and cached slack rule."""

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

from analysis import run_mix_state32_comparison as previous
from analysis.run_mix_state33_comparison import verify_state_csv
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure

CONFIGS = {
    "u200": ROOT / "yaml_config/_HLPPO_mch2_u300_n15_g1_noapp.yml",
    "u300": ROOT / "yaml_config/HLPPO_mch2_u300_n15_g1_noapp_state33_op1_l1_ent010_005.yml",
}
SOURCE = ROOT / "analysis_results/mix_state33_op1_3s5_p6_20261019"
OUTPUT = ROOT / "analysis_results/mix_state33_l1_ent_200_vs_300_3s5_20261020"
METHODS = {
    "u200": "HRL state33 lambda1 entropy .01-.005 (200 updates)",
    "u300": "HRL state33 lambda1 entropy .01-.005 (300 updates)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
SCENARIOS, SEEDS, METRICS = previous.SCENARIOS, previous.SEEDS, previous.METRICS
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, origin):
    with patch.dict(previous.METHODS, METHODS):
        row = previous.canonical_row(source, method, source_csv, origin)
    row["Training_Updates"] = {"u200": 200, "u300": 300}.get(method, "")
    row["Manual_State_Dim"] = 33 if method != "slack0" else ""
    return row


def validate_configs(values):
    expected = {
        "hl_action_mode": "lower_methods", "hl_env_scenario": "mixed_base_urgent_burst",
        "hl_ppo_num_envs": 15, "hl_ppo_minibatch_size": 800,
        "hl_ppo_instance_episodes": 10, "hl_ppo_gamma": 1., "hl_ppo_gae_lambda": 1.,
        "hl_ppo_entropy_coef": .01, "hl_ppo_entropy_end": .005,
        "hl_ppo_entropy_decay": True, "hl_ppo_lr": .00005, "hl_ppo_lr_end": .000025,
        "hl_ppo_update_epochs": 3, "hl_ppo_value_coef": .05,
        "greedy_buffer_selection": "min_slack", "greedy_max_orders_per_release": 1,
        "greedy_swap_candidates": 0, "greedy_swap_passes": 0,
        "hl_obj_stability_coef": .5, "hl_obj_performance_coef": .5,
        "hl_td_signal_source": "agent_only", "hl_td_credit_mode": "step_only",
        "hl_td_reward_coef": .125, "hl_mk_reward_coef": .125,
        "hl_stability_reward_coef": .005, "hl_buffer_penalty_coef": 0.,
    }
    for method, value in values.items():
        for key, wanted in {**expected, "hl_ppo_updates": int(method[1:])}.items():
            if value.get(key) != wanted:
                raise ValueError(f"Unexpected {method} configuration: {key}")
    changed = {key for key in values["u200"].keys() | values["u300"].keys()
               if values["u200"].get(key) != values["u300"].get(key)}
    if changed != {"hl_ppo_updates", "hl_ppo_name", "hl_ppo_model_path"}:
        raise ValueError(f"Unpaired training configurations: {changed}")


def load_cached():
    path = SOURCE / "all_seed_results.csv"
    rows = [canonical_row(row, "slack0", path, "cached_not_rerun")
            for row in read_csv(path) if row["Method_Key"] == "slack0"]
    if {(row["Scenario"], int(row["Seed"])) for row in rows} != {
        (scenario, seed) for scenario in SCENARIOS for seed in SEEDS
    } or len(rows) != 15:
        raise ValueError("Expected exactly 15 cached slack controls; do not rerun them")
    return rows


def verify_row(row, hashes):
    previous.verify_row(row, hashes)
    if row["Method_Key"] == "slack0":
        return
    output = row["Output_Dir"]
    verify_state_csv(output)
    steps, _, executed, _ = inspect_run(output, 160, row["Method_Key"])
    if float(steps[-1]["Buffer_Jobs_After"]) != 0:
        raise ValueError("The final buffer is not empty")
    audit = read_csv(row["Selection_Audit_Path"])
    if len(audit) != executed["Greedy"] or any(int(r["Selected_Count"]) != 1 for r in audit):
        raise ValueError("Greedy must release exactly one minimum ordinary-slack job")


def preflight():
    import torch

    values = {method: yaml.safe_load(path.read_text(encoding="utf-8-sig"))
              for method, path in CONFIGS.items()}
    validate_configs(values)
    paths = [Path(__file__), Path(previous.__file__), SOURCE / "manifest.json",
             SOURCE / "all_seed_results.csv"]
    for method, value in values.items():
        weight = ROOT / value["hl_ppo_model_path"]
        state = torch.load(weight, map_location="cpu", weights_only=True)
        for key in ("actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight"):
            if state[key].shape[1] != 33:
                raise ValueError(f"Expected 33 inputs in {weight}")
        if state["policy_head.weight"].shape[0] != 3:
            raise ValueError(f"Expected HOLD/PPO/Greedy in {weight}")
        log = ROOT / "train_log/high_level" / f"train_log_{value['hl_ppo_name']}.csv"
        if [int(r["Update"]) for r in read_csv(log)] != list(range(1, value["hl_ppo_updates"] + 1)):
            raise ValueError(f"Incomplete training: {method}")
        timing = log.with_name(f"time_{value['hl_ppo_name']}.txt")
        metadata = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
        for key in ("hl_ppo_updates", "hl_ppo_gae_lambda", "hl_ppo_entropy_coef",
                    "hl_ppo_entropy_end", "hl_ppo_minibatch_size", "hl_ppo_num_envs"):
            if float(metadata["updates" if key == "hl_ppo_updates" else key]) != value[key]:
                raise ValueError(f"Training metadata mismatch: {method} {key}")
        train_seeds = {int(value["hl_ppo_train_seed"]) + slot * 100_000 + instance
                       for slot in range(15)
                       for instance in range(value["hl_ppo_updates"] // value["hl_ppo_instance_episodes"] + 2)}
        if train_seeds.intersection(SEEDS):
            raise ValueError("Test seeds overlap training instances")
        paths.extend((CONFIGS[method], weight, log, timing, ROOT / value["ll_ppo_model_path"]))
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    for name in (*CORE_FILES, values["u200"]["ll_ppo_model_path"]):
        path = ROOT / name
        old = historical["inputs_sha256"].get(str(path), historical["inputs_sha256"].get(name))
        if old != sha256(path):
            raise ValueError(f"Historical simulation contract changed: {name}")
        paths.append(path)
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached}
    for row in cached:
        verify_row(row, hashes)
    return values, cached, hashes, {str(path): sha256(path) for path in paths}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def job_id(method, scenario, seed):
    return f"{method}_{scenario}_s{seed}"


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIGS["u200"], "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_new(values, method, scenario, seed, root):
    import hrl_orchestrator

    root = Path(root)
    key = job_id(method, scenario, seed)
    print(f"[START] {key}", flush=True)
    run_root = configure(_configs, _base, values, scenario, method, seed, root)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    audit = []
    console = root / "console" / f"{key}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         previous.audit_min_slack(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean),
            burst_K=int(_configs.burst_size), plot_global_dir=str(run_root),
            write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    _, counts, _, _ = inspect_run(output, 160, method)
    audit_path = root / "selection_audits" / f"{key}.csv"
    write_csv(audit_path, audit)
    # A header is still needed when the policy never requests Greedy.
    if not audit:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text("Time,Buffer_Before,Selected_Count,Selected_Job_IDs,Selected_Slacks,Selected_Positive\n", encoding="utf-8")
    source = {
        "Scenario": scenario, "Seed": seed, "Method_Key": method, "Makespan": mk,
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
    row = canonical_row(source, method, root / "new_model_results.csv", "new_simulation")
    # Persist the native result before independent checks or coordinator processing.
    save_json(root / "completed" / f"{key}.json", row)
    check_close(row["OBJ"], stats["objective"], "Native OBJ")
    return row


def report(rows, root):
    tables, summaries, differences, all_steps = [], [], [], []
    for scenario in SCENARIOS:
        local = []
        for method in METHODS:
            group = [r for r in rows if r["Scenario"] == scenario and r["Method_Key"] == method]
            if len(group) != 5 or {int(r["Seed"]) for r in group} != set(SEEDS):
                raise ValueError(f"Incomplete group: {scenario} {method}")
            summary = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            table = dict(summary)
            for key, label in METRICS.items():
                mean = statistics.fmean(float(r[key]) for r in group)
                std = statistics.pstdev(float(r[key]) for r in group)
                summary[key + "_Mean"], summary[key + "_Std"] = mean, std
                table[label] = f"{mean:.2f}({std:.2f})"
            local.append(table)
            summaries.append(summary)
            print({k: table[k] for k in ("Scenario", "Method_Key", "MK", "TD", "SC", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)
        tables.extend(local)
        write_csv(root / "tables" / f"{scenario}.csv", local)
        for seed in SEEDS:
            selected = {r["Method_Key"]: r for r in rows
                        if r["Scenario"] == scenario and int(r["Seed"]) == seed}
            for method, reference in (("u200", "slack0"), ("u300", "slack0"), ("u300", "u200")):
                a, b = selected[method], selected[reference]
                differences.append({
                    "Scenario": scenario, "Seed": seed, "Method_Key": method, "Reference": reference,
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
    print("[PREFLIGHT] Both trained models verified; 15 unchanged cached slack controls; 33 states; 30 new simulations.", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    manifest = {
        "config_snapshots": values, "inputs_sha256": fingerprints, "environment_sha256": hashes,
        "protocol": {"scenarios": list(SCENARIOS), "seeds": list(SEEDS), "methods": METHODS,
                     "new_simulations": 30, "cached_controls": 15, "device": "cpu", "plots": False,
                     "horizon": 160, "decision_interval": 1, "relocation": [50, 50],
                     "workers": args.workers, "torch_threads_per_worker": 1,
                     "action_counts": "requested STEP actions before terminal overrides",
                     "objective": ".25*(MK+TD)+.5*(.001*ASD+.1*Flip+2*MCh)",
                     "limits": "Independent 200/300 runs have different decay horizons. Parallel runtime is not a solver benchmark."},
    }
    if args.resume:
        old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if any(old[key] != value for key, value in manifest.items()):
            raise ValueError("Input/protocol changes prevent resuming this result directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "manifest.json", {**manifest, "created_utc": datetime.now(timezone.utc).isoformat()})
    fresh, failures = [], []
    completed = root / "completed"
    for path in sorted(completed.glob("*.json")) if completed.exists() else []:
        row = json.loads(path.read_text(encoding="utf-8"))
        verify_row(row, hashes)
        fresh.append(row)
    done = {(r["Method_Key"], r["Scenario"], int(r["Seed"])) for r in fresh}
    if len(done) != len(fresh):
        raise ValueError("Duplicate saved cases")
    jobs = [(method, scenario, seed) for scenario in SCENARIOS for seed in SEEDS
            for method in CONFIGS if (method, scenario, seed) not in done]
    start = time.monotonic()
    write_csv(root / "all_seed_results.csv", fresh + cached)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        pending = {pool.submit(run_new, values[method], method, scenario, seed, root):
                   job_id(method, scenario, seed) for method, scenario, seed in jobs}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not ready:
                print(f"[WAIT] done={len(fresh)}/30 errors={len(failures)} remaining={len(pending)} elapsed={time.monotonic()-start:.0f}s", flush=True)
            for future in ready:
                key = pending.pop(future)
                try:
                    row = future.result()
                    verify_row(row, hashes)
                    fresh.append(row)
                    fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"]), r["Method_Key"]))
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
        raise RuntimeError(f"Completed {len(fresh)}/30; {len(failures)} failed checks/cases; all other jobs were retained")
    for path, digest in fingerprints.items():
        if sha256(path) != digest:
            raise ValueError(f"Protected input changed: {path}")
    report(fresh + cached, root)
    save_json(root / "verification.json", {"new_simulations": 30, "cached_controls": 15,
                                           "inputs_unchanged": True, "all_checks_passed": True})
    print(f"[COMPLETE] 30 new, 15 cached; all checks passed: {root}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
