"""Evaluate the trained OP1-state model; never rerun historical controls."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import subprocess
import sys
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_mix_state32_comparison as previous
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv,
    sha256, unique_file, write_csv,
)
from analysis.run_hlppo005_vs_slack0_3scenarios import import_project_modules
from analysis.run_mch2_r3_comparison import configure

CONFIG = ROOT / "yaml_config/HLPPO_mch2_u300_n15_g1_noapp.yml"
SOURCE = ROOT / "analysis_results/mix_state32_3scenarios_5s_20261019"
OUTPUT = ROOT / "analysis_results/mix_state33_op1_3s5_p6_20261019"
SCENARIOS = previous.SCENARIOS
SEEDS = previous.SEEDS
METHODS = {
    "state33": "HRL OP1 state33 (200 updates)",
    "state32": "HRL state32 (300 updates, cached)",
    "mch2_300x15": "HRL original mch2 300x15 (cached)",
    "slack0": "Slack<0 or no future machine work (cached)",
}
METRICS = previous.METRICS
_hrl = _configs = _base = None


def canonical_row(source, method, source_csv, origin):
    with patch.dict(previous.METHODS, {method: METHODS[method]}):
        result = previous.canonical_row(source, method, source_csv, origin)
    result["Training_Updates"] = 200 if method == "state33" else (300 if method != "slack0" else "")
    result["Manual_State_Dim"] = 33 if method == "state33" else (32 if method == "state32" else "")
    return result


class StripDocs(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body.pop(0)
        return node


def greedy_compatibility(reference_bytes, current_bytes):
    """Prove default insertion/search AST is unchanged by the OP1-only probe."""
    old, new = ast.parse(reference_bytes), ast.parse(current_bytes)
    exported = [n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "greedy_op1_start"]
    if len(exported) != 1:
        raise ValueError("Expected exactly the new OP1 helper")
    new.body.remove(exported[0])
    core = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == "_greedy_insert_core")
    if core.args.kwonlyargs[-1].arg != "probe_first_operation" or not isinstance(core.args.kw_defaults[-1], ast.Constant) or core.args.kw_defaults[-1].value is not False:
        raise ValueError("The probe must be opt-in, with default False")
    core.args.kwonlyargs.pop()
    core.args.kw_defaults.pop()

    class RemoveProbe(ast.NodeTransformer):
        count = 0

        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == "probe_first_operation":
                if node.orelse or len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
                    raise ValueError("Unexpected probe branch")
                self.count += 1
                return None
            return self.generic_visit(node)

    remove = RemoveProbe()
    remove.visit(core)
    if remove.count != 1:
        raise ValueError("Expected exactly one early-return probe branch")
    old, new = StripDocs().visit(old), StripDocs().visit(new)
    if ast.dump(old, include_attributes=False) != ast.dump(new, include_attributes=False):
        raise ValueError("Actual Greedy/search behavior differs from the historical control")
    return True


def verify_state_csv(output):
    previous.verify_arrival_states(output)
    raw = [r for r in read_csv(unique_file(output, "_raw_state.csv")) if r["Event_ID"].isdigit()]
    observed = [r for r in read_csv(unique_file(output, "_agent_state.csv")) if r["Event_ID"].isdigit()]
    steps, _, _, _ = inspect_run(output, 160, "state33")
    assert len(raw) == len(observed) == len(steps) == 160
    for a, b, step in zip(raw, observed, steps):
        if not math.isclose(float(a["Raw_Candidate_OP1_Slack"]), 50 * float(b["Norm_Candidate_OP1_Slack"]), rel_tol=1e-6, abs_tol=5e-4):
            raise ValueError("Raw/normalized OP1 feature mismatch")
        check_close(a["Raw_Candidate_OP1_Slack"], step["Candidate_OP1_Slack"], "STEP OP1 slack")
        if float(a["Raw_Buffer_Count"]) == 0:
            check_close(a["Raw_Candidate_OP1_Slack"], 0, "Empty-buffer OP1 slack")
        if float(a["Raw_Candidate_OP1_Slack"]) > float(a["Raw_Buf_Min_Slack"]) + 1e-4:
            raise ValueError("OP1 waiting cannot increase ordinary slack")


def verify_row(row, hashes):
    previous.verify_row(row, hashes)
    if row["Method_Key"] == "state33":
        verify_state_csv(row["Output_Dir"])
        steps, _, executed, _ = inspect_run(row["Output_Dir"], 160, "state33")
        assert int(steps[-1]["Buffer_Jobs_After"]) == 0
        audit = read_csv(row["Selection_Audit_Path"])
        assert len(audit) == executed["Greedy"]
        assert all(int(r["Selected_Count"]) == 1 for r in audit)


def load_cached():
    path = SOURCE / "all_seed_results.csv"
    cached = [canonical_row(r, r["Method_Key"], path, "cached_not_rerun")
              for r in read_csv(path) if r["Method_Key"] in METHODS and r["Method_Key"] != "state33"]
    assert len(cached) == 45
    assert {(r["Scenario"], int(r["Seed"]), r["Method_Key"]) for r in cached} == {
        (scenario, seed, method) for scenario in SCENARIOS for seed in SEEDS for method in tuple(METHODS)[1:]}
    return cached


def preflight():
    import torch

    values = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    expected = dict(hl_ppo_updates=200, hl_ppo_num_envs=15, hl_ppo_minibatch_size=800,
                    hl_ppo_instance_episodes=10, hl_ppo_gamma=1., hl_ppo_gae_lambda=.98,
                    hl_ppo_lr_end=.000025, hl_ppo_entropy_end=.001,
                    hl_action_mode="lower_methods", greedy_buffer_selection="min_slack",
                    greedy_max_orders_per_release=1, greedy_swap_candidates=0, greedy_swap_passes=0,
                    hl_obj_stability_coef=.5, hl_obj_performance_coef=.5,
                    hl_td_reward_coef=.125, hl_mk_reward_coef=.125,
                    hl_stability_reward_coef=.005, hl_buffer_penalty_coef=0.)
    if any(values[k] != value for k, value in expected.items()):
        raise ValueError("Unexpected trained OP1-state configuration")
    weights_path = ROOT / values["hl_ppo_model_path"]
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert weights["policy_head.weight"].shape[0] == 3
    for name in ("actor_trunk.blocks.0.linear.weight", "critic_trunk.blocks.0.linear.weight"):
        assert weights[name].shape[1] == 33
    log = ROOT / "train_log/high_level" / f"train_log_{values['hl_ppo_name']}.csv"
    timing = log.with_name(f"time_{values['hl_ppo_name']}.txt")
    assert [int(r["Update"]) for r in read_csv(log)] == list(range(1, 201))
    metadata = dict(line.split("=", 1) for line in timing.read_text().splitlines() if "=" in line)
    for name in expected:
        meta_name = "updates" if name == "hl_ppo_updates" else name
        if meta_name in metadata:
            try:
                assert float(metadata[meta_name]) == float(values[name]), name
            except ValueError:
                assert metadata[meta_name] == str(values[name]), name
    prior = json.loads((SOURCE / "manifest.json").read_text())
    for name in ("hl_env_scenarios.py", "dynamic_job_stream.py", "ll_fjsp_env.py", "model/ll_dan_model.py",
                 "stability_metrics.py", "lower_schedule_validation.py", values["ll_ppo_model_path"]):
        expected_hash = prior["inputs_sha256"].get(name, prior["inputs_sha256"].get(str(ROOT / name)))
        assert expected_hash == sha256(ROOT / name), name
    reference = subprocess.run(["rtk", "proxy", "git", "show", "HEAD:greedy_insertion.py"],
                               capture_output=True, check=True).stdout
    assert hashlib.sha256(reference).hexdigest() == prior["inputs_sha256"]["greedy_insertion.py"]
    greedy_compatibility(reference, (ROOT / "greedy_insertion.py").read_bytes())
    cached = load_cached()
    hashes = {f"{r['Scenario']}:{r['Seed']}": r["Environment_SHA256"] for r in cached if r["Method_Key"] == "state32"}
    for row in cached:
        verify_row(row, hashes)
    instances = {int(values["hl_ppo_train_seed"]) + slot * 100_000 + instance
                 for slot in range(15) for instance in range(22)}
    assert not instances.intersection(SEEDS)
    files = [ROOT / name for name in CORE_FILES] + [CONFIG, weights_path, ROOT / values["ll_ppo_model_path"],
             log, timing, SOURCE / "all_seed_results.csv", SOURCE / "manifest.json", Path(__file__), Path(previous.__file__)]
    inputs = {str(path): sha256(path) for path in files}
    return values, cached, hashes, inputs, metadata


def init_worker():
    global _hrl, _configs, _base
    _hrl, _configs = import_project_modules(CONFIG, "cpu")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _base = copy.deepcopy(vars(_configs))


def run_new(values, scenario, seed):
    import hrl_orchestrator
    run_root = configure(_configs, _base, values, scenario, "s33", seed, OUTPUT)
    apply_test_relocation(_configs, 50, 50)
    _configs.device = "cpu"
    audit = []
    console = OUTPUT / "console" / f"{scenario}_s{seed}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    print(f"[START] {scenario} seed{seed}", flush=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         previous.audit_min_slack(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
        mk, stats = _hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(_configs.interarrival_mean), burst_K=int(_configs.burst_size),
            plot_global_dir=str(run_root), write_outputs=True, seed_override=seed, sample_seed_override=seed)
    output = Path(stats["output_dir"])
    _, counts, _, _ = inspect_run(output, 160, "state33")
    audit_path = OUTPUT / "selection_audits" / f"{scenario}_s{seed}.csv"
    write_csv(audit_path, audit)
    source = {"Scenario": scenario, "Seed": seed, "Method_Key": "state33", "Makespan": mk,
              "Tardiness": stats["total_tardiness"], "Abs_Start_Time_Deviation": stats["abs_start_time_deviation"],
              "Pair_Flip_Count": stats["pair_flip_count"], "Machine_Change_Count": stats["machine_change_count"],
              "OBJ": stats["objective"], "Release_Count": stats["release_count"],
              "Elapsed_Time_Sec": stats["elapsed_time_sec"], "Output_Dir": str(output),
              "Environment_SHA256": sha256(unique_file(output, "_env_jobs.csv")),
              "Checkpoint_Path": str(ROOT / values["hl_ppo_model_path"]),
              "Selection_Audit_Path": str(audit_path), **{f"{k}_Count": counts[k] for k in ("HOLD", "PPO", "Greedy")}}
    result = canonical_row(source, "state33", OUTPUT / "new_model_results.csv", "new_simulation")
    check_close(result["OBJ"], stats["objective"], "Native OBJ")
    result_path = OUTPUT / "completed" / f"{scenario}_s{seed}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def report(rows):
    tables, summaries, differences, all_steps = [], [], [], []
    for scenario in SCENARIOS:
        local = []
        for method in METHODS:
            group = [r for r in rows if r["Scenario"] == scenario and r["Method_Key"] == method]
            assert len(group) == 5 and {int(r["Seed"]) for r in group} == set(SEEDS)
            summary = {"Scenario": scenario, "Method_Key": method, "Method": METHODS[method]}
            table = dict(summary)
            for field, label in METRICS.items():
                mean = statistics.fmean(float(r[field]) for r in group)
                std = statistics.pstdev(float(r[field]) for r in group)
                summary[field + "_Mean"], summary[field + "_Std"] = mean, std
                table[label] = f"{mean:.2f}({std:.2f})"
            tables.append(table)
            local.append(table)
            summaries.append(summary)
            print({k: table[k] for k in ("Scenario", "Method_Key", "MK", "TD", "SC", "OBJ", "HOLD", "PPO", "Greedy")}, flush=True)
        write_csv(OUTPUT / "tables" / f"{scenario}.csv", local)
        for seed in SEEDS:
            new = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, "state33", seed))
            for method in tuple(METHODS)[1:]:
                old = next(r for r in rows if (r["Scenario"], r["Method_Key"], int(r["Seed"])) == (scenario, method, seed))
                differences.append({"Scenario": scenario, "Seed": seed, "Reference": method,
                                    "New_OBJ": new["OBJ"], "Reference_OBJ": old["OBJ"],
                                    "OBJ_Improvement_Pct": 100 * (1 - float(new["OBJ"]) / float(old["OBJ"])),
                                    **{"Delta_" + key: float(new[key]) - float(old[key]) for key in METRICS}})
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], 160, row["Method_Key"])
        all_steps.extend({"Scenario": row["Scenario"], "Method_Key": row["Method_Key"], "Seed": row["Seed"], **step} for step in steps)
    # Historical STEP schemas predate the OP1 column; preserve the union.
    fields = list(dict.fromkeys(k for row in all_steps for k in row))
    all_steps = [{k: row.get(k, "") for k in fields} for row in all_steps]
    write_csv(OUTPUT / "comparison_table.csv", tables)
    write_csv(OUTPUT / "summary_statistics.csv", summaries)
    write_csv(OUTPUT / "paired_differences.csv", differences)
    write_csv(OUTPUT / "all_step_results.csv", all_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    values, cached, hashes, inputs, metadata = preflight()
    print("[PREFLIGHT] 33 inputs, 200 updates, lambda=.98; 45 cached controls verified; Greedy default AST equivalent.", flush=True)
    if args.preflight:
        return
    manifest = {"config_snapshot": values, "inputs_sha256": inputs, "environment_sha256": hashes,
                "training_metadata": metadata, "protocol": {"new_simulations": 15, "cached_controls": 45,
                "scenarios": SCENARIOS, "seeds": SEEDS, "horizon": 160, "decision_interval": 1,
                "relocation": [50, 50], "device": "cpu", "workers": args.workers, "plots": False,
                "comparison_limit": "State33 trained 200 updates vs state32 300; not an isolated feature ablation."}}
    if args.resume:
        saved = json.loads((OUTPUT / "manifest.json").read_text())
        if json.loads(json.dumps(manifest)) != {k: saved[k] for k in manifest}:
            raise ValueError("Inputs changed; cannot resume")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "manifest.json").write_text(json.dumps({**manifest, "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    path = OUTPUT / "new_model_results.csv"
    fresh = [canonical_row(r, "state33", path, "new_simulation") for r in read_csv(path)] if path.exists() else []
    done = {(r["Scenario"], int(r["Seed"])) for r in fresh}
    assert len(done) == len(fresh)
    for row in fresh:
        verify_row(row, hashes)
    jobs = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS if (scenario, seed) not in done]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as pool:
        futures = {pool.submit(run_new, values, *job): job for job in jobs}
        try:
            for future in as_completed(futures):
                row = future.result()
                verify_row(row, hashes)
                fresh.append(row)
                fresh.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), int(r["Seed"])))
                write_csv(path, fresh)
                write_csv(OUTPUT / "all_seed_results.csv", fresh + cached)
                print(f"[DONE {len(fresh)}/15] {row['Scenario']} seed{row['Seed']} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} SC={row['Stability_Cost']:.2f} OBJ={row['OBJ']:.2f} H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']}", flush=True)
        except Exception:
            for future in futures:
                future.cancel()
            for process in pool._processes.values():
                process.terminate()
            raise
    assert len(fresh) == 15
    assert all(sha256(Path(path)) == digest for path, digest in inputs.items())
    report(fresh + cached)
    print(f"[COMPLETE] 15 new / 45 cached; all instance, action, feature, stability and OBJ checks passed: {OUTPUT}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
