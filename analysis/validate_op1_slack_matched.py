"""Outcome-blind slack matching, followed by same-state PPO interventions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import copy
import json
import multiprocessing
from pathlib import Path
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import run_state32_counterfactual as cf
from analysis.check_op1_slack_signal import work_estimate
from analysis.run_baseline_sensitivity import (
    CORE_FILES, apply_test_relocation, check_close, inspect_run, read_csv, sha256,
    unique_file, write_csv,
)
from analysis.run_mch2_r3_comparison import configure

OUTPUT = ROOT / "analysis_results/s32_op1_matched_20261019"
TRACES = (("baseline", 3), ("urgent", 2), ("burst_cluster", 2))


def source_row(results, scenario, seed, method="state32"):
    return next(r for r in results if r["Scenario"] == scenario and int(r["Seed"]) == seed
                and r["Method_Key"] == method)


def collect_trace(values, scenario, seed, results):
    import greedy_insertion as greedy
    import numpy as np
    import torch

    name = f"{scenario}_s{seed}"
    cache = OUTPUT / "collected" / f"{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    source = source_row(results, scenario, seed)
    hrl, configs = cf._hrl, cf._configs
    run_root = configure(configs, cf._base, values, scenario, "probe_collection", seed, OUTPUT)
    apply_test_relocation(configs, 50, 50)
    configs.device = "cpu"
    original_world, original_state = hrl.create_dynamic_world, hrl.calculate_hl_gate_state
    original_mask, original_insert = hrl.mask_hl_action_logits, greedy.greedy_insert
    original_prepare = greedy._prepare_incremental_evaluator
    captured, records, first = {"event": 0, "record": None}, [], {}
    progress_stream = sys.stdout

    def world(*args, **kwargs):
        result = original_world(*args, **kwargs)
        captured["orch"] = result[2]
        return result

    def state(*args, **kwargs):
        result = original_state(*args, **kwargs)
        captured.update(time=float(args[2]), observation=result.copy())
        return result

    def mask(logits, available):
        result = original_mask(logits, available)
        captured["event"] += 1
        captured["record"] = None
        if int(torch.argmax(result, dim=1).item()) != 2 or captured["event"] == 160:
            return result
        orch = captured["orch"]
        snapshot = {
            "time": captured["time"], "observation": captured["observation"],
            "mft": orch.machine_free_time, "orch_time": orch.t,
            "global_rows": orch._global_rows, "last_rows": orch._last_full_rows,
            "history_finishes": orch._job_history_finishes,
            "buffer": [cf.job_snapshot(j) for j in orch.buffer],
            "scheduled_jobs": [cf.job_snapshot(j) for j in orch._last_jobs_snapshot],
            "release_count": orch._release_count,
            "generator_rng": orch.generator.rng.bit_generator.state,
            "generator_next_id": orch.generator._next_id,
            "numpy_rng": np.random.get_state(), "random_rng": random.getstate(),
            "torch_rng": torch.get_rng_state().tolist(),
        }
        captured["record"] = {
            "Scenario": scenario, "Seed": seed, "Event": captured["event"],
            "Time": captured["time"], "Preaction_SHA256": cf.digest(snapshot),
            "Buffer_Count": len(orch.buffer),
            "Observed_Min_Slack": float(captured["observation"][2]) * 50,
        }
        return result

    def prepare(*args, **kwargs):
        key, current = args[6], args[7]
        if "key" not in first:
            first["key"] = key
        elif "start" not in first and first["key"] in current["start"]:
            first["start"] = current["start"][first["key"]]
        return original_prepare(*args, **kwargs)

    def insert(*args, **kwargs):
        record = captured.get("record")
        if record is None:
            return original_insert(*args, **kwargs)
        new_jobs = args[2]
        assert len(new_jobs) == 1
        candidate = cf.job_snapshot(new_jobs[0])
        due = float(candidate["meta"]["due_date"])
        work = work_estimate(candidate)
        first.clear()
        rows = original_insert(*args, **kwargs)
        ops = sorted((r for r in rows if int(r["job"]) == candidate["id"]), key=lambda r: r["op"])
        start = first.get("start", ops[0]["start"])
        record.update(Candidate_ID=candidate["id"], Due=due, Work=work,
                      Urgent=int(bool(candidate["meta"].get("is_urgent", False))),
                      Ordinary_Slack=due - record["Time"] - work,
                      OP1_Start=start, OP1_Slack=due - start - work,
                      Full_Insert_Slack=due - ops[-1]["end"],
                      Candidate_TD=max(0., ops[-1]["end"] - due))
        records.append(record)
        captured["record"] = None
        if len(records) % 25 == 0:
            print(f"[COLLECT] {name} event={captured['event']} Greedy={len(records)}", file=progress_stream, flush=True)
        return rows

    console = OUTPUT / "console" / f"collect_{name}.log"
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("w", encoding="utf-8") as handle, redirect_stdout(handle), \
         patch.object(hrl, "create_dynamic_world", world), \
         patch.object(hrl, "calculate_hl_gate_state", state), \
         patch.object(hrl, "mask_hl_action_logits", mask), \
         patch.object(greedy, "greedy_insert", insert), \
         patch.object(greedy, "_prepare_incremental_evaluator", prepare):
        mk, stats = hrl.run_event_driven_until_nevents(
            max_events=160, interarrival_mean=float(configs.interarrival_mean), burst_K=int(configs.burst_size),
            plot_global_dir=str(run_root), write_outputs=True, seed_override=seed, sample_seed_override=seed)
    expected, _, _, _ = inspect_run(source["Output_Dir"], 160, "state32")
    actual, _, _, _ = inspect_run(stats["output_dir"], 160, "probe_collection")
    cf.compare_steps(actual, expected, 160)
    assert len(records) == sum(int(r["Action_Requested"]) == 2 for r in expected[:-1])
    assert sha256(unique_file(stats["output_dir"], "_env_jobs.csv")) == source["Environment_SHA256"]
    metrics = cf.final_metrics(mk, stats)
    check_close(metrics["OBJ"], source["OBJ"], "Native replay OBJ")
    for record in records:
        assert abs(record["Ordinary_Slack"] - record["Observed_Min_Slack"]) < 1e-3
    result = {"Scenario": scenario, "Seed": seed, "Records": records, "Native_Final": metrics,
              "Output_Dir": stats["output_dir"], "Verified_All_160_STEP_Rows": True}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[COLLECT DONE] {name}: {len(records)} Greedy events, full native replay verified", flush=True)
    return result


def select_pairs(records):
    """Match on ordinary slack without inspecting candidate TD or future OBJ."""
    selected = []
    original_cases = set(cf.CASES.values())
    for scenario, seed in TRACES:
        pool = [r for r in records if (r["Scenario"], int(r["Seed"])) == (scenario, seed)
                and 0 < float(r["Ordinary_Slack"]) <= 500
                and (scenario, seed, int(r["Event"])) not in original_cases]
        negative = [r for r in pool if float(r["OP1_Slack"]) < 0]
        positive = [r for r in pool if float(r["OP1_Slack"]) > 0]
        if not negative or not positive:
            raise ValueError(f"No opposite-sign pair with ordinary slack in (0,500]: {scenario}")
        a, b = min(((a, b) for a in negative for b in positive),
                   key=lambda pair: (abs(float(pair[0]["Ordinary_Slack"]) - float(pair[1]["Ordinary_Slack"])),
                                     int(pair[0]["Event"]), int(pair[1]["Event"])))
        gap = abs(float(a["Ordinary_Slack"]) - float(b["Ordinary_Slack"]))
        for sign, row in (("negative", a), ("positive", b)):
            abbreviation = {"baseline": "b", "urgent": "u", "burst_cluster": "m"}[scenario]
            selected.append({**row, "Case": f"{abbreviation}{seed}e{row['Event']}",
                             "Sign_Group": sign, "Pair_Ordinary_Slack_Gap": gap})
    return selected


def intervene(row, values, results):
    case = row["Case"]
    cf.OUTPUT = OUTPUT / "counterfactuals"
    cf.CASES = {case: (row["Scenario"], int(row["Seed"]), int(row["Event"]))}
    cache = cf.OUTPUT / "completed" / f"{case}_PPO.json"
    if not cache.exists():
        # Earlier analysis labels can exceed Windows' native output path limit.
        for path in cache.parent.glob("*_PPO.json"):
            saved = json.loads(path.read_text())
            if (saved["Scenario"], int(saved["Seed"]), int(saved["Event"])) == cf.CASES[case]:
                cache = path
                break
    if cache.exists():
        result = json.loads(cache.read_text())
    else:
        source = source_row(results, row["Scenario"], int(row["Seed"]))
        reference = source_row(results, row["Scenario"], int(row["Seed"]), "slack0")
        expected, _, _, _ = inspect_run(source["Output_Dir"], 160, "state32")
        print(f"[PPO START] {case}", flush=True)
        result = cf.run_branch(case, "PPO", values, source, reference, expected, 2)
        if result["Preaction_SHA256"] != row["Preaction_SHA256"]:
            raise ValueError(f"Counterfactual boundary differs from collected state: {case}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result, indent=2), encoding="utf-8")
    assert result["Preaction_SHA256"] == row["Preaction_SHA256"]
    result = {**result, "Recorded_Case": result["Case"], "Case": case}
    print(f"[PPO DONE] {case} final delta OBJ={result['Delta_OBJ_vs_Native']:+.2f}", flush=True)
    return result


def preflight():
    import yaml
    values = yaml.safe_load(cf.CONFIG.read_text(encoding="utf-8-sig"))
    source = json.loads((cf.SOURCE / "manifest.json").read_text())
    assert values == source["config_snapshot"], "YAML changed"
    for name in CORE_FILES:
        assert sha256(ROOT / name) == source["inputs_sha256"][name], name
    files = [ROOT / name for name in CORE_FILES] + [cf.CONFIG, ROOT / values["hl_ppo_model_path"],
             ROOT / values["ll_ppo_model_path"], cf.SOURCE / "all_seed_results.csv", Path(__file__)]
    hashes = {str(p): sha256(p) for p in files}
    results = read_csv(cf.SOURCE / "all_seed_results.csv")
    return values, results, hashes


def report(records, selected, interventions):
    rows = []
    for selected_row in selected:
        result = next(r for r in interventions if r["Case"] == selected_row["Case"])
        source = source_row(read_csv(cf.SOURCE / "all_seed_results.csv"), selected_row["Scenario"], int(selected_row["Seed"]))
        delta = float(result["OBJ"]) - float(source["OBJ"])
        rows.append({**selected_row, "Greedy_Final_OBJ": float(source["OBJ"]),
                     "PPO_Final_OBJ": result["OBJ"], "PPO_Minus_Greedy_Final_OBJ": delta,
                     "Better_Of_PPO_Greedy": "PPO" if delta < 0 else "Greedy",
                     "Signal_Agrees_With_Final_Preference": int((float(selected_row["OP1_Slack"]) < 0) == (delta < 0)),
                     "PPO_Immediate_Old_Job_TD_Change": result["Old_Job_TD_Change"],
                     "PPO_Immediate_SC": result["Immediate_SC"]})
    write_csv(OUTPUT / "matched_final_results.csv", rows)
    print("[MATCHED RESULTS]", flush=True)
    for row in rows:
        print({k: row[k] for k in ("Scenario", "Event", "Ordinary_Slack", "OP1_Slack", "PPO_Minus_Greedy_Final_OBJ")}, flush=True)
    summary = {
        "Native_Greedy_Events": len(records), "Selected_Matched_Events": len(rows),
        "Matched_Final_Preference_Correct": sum(r["Signal_Agrees_With_Final_Preference"] for r in rows),
        "Protocol": "One trace per scenario; match opposite OP1 signs using ordinary slack only; force PPO only at target then original policy; cached native final OBJ.",
        "Scope": "Exploratory matched examples, not unbiased accuracy or proof that existing states are insufficient.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("collect", "select", "intervene", "all"), default="all")
    args = parser.parse_args()
    values, results, hashes = preflight()
    manifest = OUTPUT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())["inputs_sha256"] == hashes, "Inputs changed"
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps({"traces": TRACES, "inputs_sha256": hashes,
            "selection_rule": "Within scenario/seed, exclude original six, ordinary slack (0,500], closest opposite OP1-sign pair; no outcome-based selection."}, indent=2), encoding="utf-8")
    if args.phase in ("collect", "all"):
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn"), initializer=cf.init_worker) as executor:
            futures = [executor.submit(collect_trace, values, scenario, seed, results) for scenario, seed in TRACES]
            for future in as_completed(futures):
                future.result()
    traces = [json.loads((OUTPUT / "collected" / f"{scenario}_s{seed}.json").read_text()) for scenario, seed in TRACES]
    records = [r for trace in traces for r in trace["Records"]]
    write_csv(OUTPUT / "all_native_greedy_events.csv", records)
    if args.phase == "collect":
        return
    selected = select_pairs(records)
    write_csv(OUTPUT / "selected_pairs.csv", selected)
    for row in selected:
        print(f"[PAIR] {row['Case']} ordinary={row['Ordinary_Slack']:.2f} OP1={row['OP1_Slack']:.2f} pair_gap={row['Pair_Ordinary_Slack_Gap']:.2f}", flush=True)
    if args.phase in ("intervene", "all"):
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn"), initializer=cf.init_worker) as executor:
            futures = [executor.submit(intervene, row, values, results) for row in selected]
            interventions = [future.result() for future in as_completed(futures)]
        report(records, selected, interventions)
    assert all(sha256(Path(p)) == value for p, value in hashes.items()), "Protected inputs changed"


if __name__ == "__main__":
    main()
