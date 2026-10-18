"""Evaluate frozen HRL policies with unrestricted five-smallest tail-slack jobs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, METHODS, TABLE_LABELS, check_close, import_project_modules,
    inspect_run, read_csv, run_case, sha256, validate_results, write_csv,
)

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
OUTPUT = ROOT / "analysis_results/greedy_min5_baseline_4models_5s_20261015"
MODEL_KEYS = ("s100p000", "s070p030", "s050p050", "s030p070")


def ranked_buffer(orch, t_now=None):
    from model.hl_gate_state import compute_buffer_slack_stats

    reference = orch.tail_slack_reference_time(t_now)
    ranked = [(float(compute_buffer_slack_stats([job], reference_time=reference)["avg_slack"]), job)
              for job in orch.buffer]
    if any(not math.isfinite(slack) for slack, _ in ranked):
        raise ValueError("Expected finite buffer tail slacks")
    return sorted(ranked, key=lambda pair: pair[0])


def select_min5(orch, t_now=None):
    return [job for _, job in ranked_buffer(orch, t_now)[:5]]


@contextmanager
def min5_selection(orch_class, audit):
    original_release = orch_class.event_release_and_reschedule

    def release(orch, t_e, *args, **kwargs):
        method = kwargs.get("lower_method")
        if method != "greedy_insertion":
            return original_release(orch, t_e, *args, **kwargs)
        reference = orch.tail_slack_reference_time(t_e)
        ranked = ranked_buffer(orch, t_e)
        chosen = ranked[:5]
        result = original_release(orch, t_e, *args, **kwargs)
        expected = [int(job.job_id) for _, job in chosen]
        if result["released_job_ids"] != expected:
            raise ValueError("Actual Greedy release differs from the five-smallest selection")
        audit.append({
            "Time": float(t_e), "Tail_Reference_Time": reference,
        })
        audit[-1].update({
            "Buffer_Before": len(ranked), "Selected_Count": len(chosen),
            "Selected_Job_IDs": json.dumps(expected),
            "Selected_Tail_Slacks": json.dumps([slack for slack, _ in chosen]),
            "Selected_Negative": sum(slack < 0 for slack, _ in chosen),
            "Selected_Zero": sum(slack == 0 for slack, _ in chosen),
            "Selected_Positive": sum(slack > 0 for slack, _ in chosen),
        })
        return result

    with patch.object(orch_class, "greedy_buffer_candidates", select_min5), \
            patch.object(orch_class, "event_release_and_reschedule", release):
        yield


def load_source(source, seeds, methods):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    if (protocol["device"], protocol["decision_interval"], protocol["greedy_swap"]) != ("cpu", 1, [50, 50]):
        raise ValueError("Reference must use CPU, per-arrival decisions, relocation 50x50")
    fingerprints = {}
    for name in CORE_FILES:
        fingerprints[name] = sha256(ROOT / name)
        if fingerprints[name] != manifest["inputs_sha256"][name]:
            raise ValueError(f"Core implementation differs from reference: {name}")
    values = {method: copy.deepcopy(manifest["yaml_configs"][method]) for method in methods}
    rows = [row for row in read_csv(source / "all_seed_results.csv")
            if row["Method_Key"] in methods and int(row["Seed"]) in seeds]
    validate_results(rows, seeds, protocol["horizon"], complete=True, methods=methods)
    paths = {}
    for method, config in values.items():
        group = [row for row in rows if row["Method_Key"] == method]
        paths[method] = Path(group[0]["Config_Path"])
        for key in ("hl_ppo_model_path", "ll_ppo_model_path"):
            path = ROOT / config[key]
            expected = manifest["inputs_sha256"][str(path.relative_to(ROOT))]
            if sha256(path) != expected:
                raise ValueError(f"Checkpoint differs from reference: {path}")
            fingerprints[str(path)] = expected
    for path in (source / "all_seed_results.csv", source / "manifest.json", Path(__file__),
                 ROOT / "analysis/run_baseline_sensitivity.py", ROOT / "analysis/run_mch2_r3_comparison.py",
                 *paths.values()):
        fingerprints[str(path.resolve())] = sha256(path)
    return values, paths, fingerprints, rows, protocol["horizon"]


def validate_new(rows, old, seeds, horizon, methods, complete=False):
    validate_results(rows, seeds, horizon, complete=complete, methods=methods)
    reference = {(r["Method_Key"], int(r["Seed"])): r for r in old}
    for row in rows:
        prior = reference[row["Method_Key"], int(row["Seed"])]
        for field in ("Environment_SHA256", "Checkpoint_Path"):
            if row[field] != prior[field]:
                raise ValueError(f"Paired {field} mismatch")
        if row["Greedy_Selection"] != "smallest_tail_slack_up_to_5_no_cutoff":
            raise ValueError("Unexpected candidate selection")
        audit = read_csv(row["Selection_Audit_Path"]) if int(row["Greedy_Release_Queries"]) else []
        if len(audit) != int(row["Greedy_Release_Queries"]):
            raise ValueError("Incomplete Greedy selection audit")
        for call in audit:
            slacks = json.loads(call["Selected_Tail_Slacks"])
            if len(slacks) != min(5, int(call["Buffer_Before"])) or slacks != sorted(slacks):
                raise ValueError("Greedy selection count/order mismatch")


def create_reports(root, rows, old, seeds, horizon, methods):
    validate_new(rows, old, seeds, horizon, methods, complete=True)
    fields = (*METRICS, "Configured_OBJ")
    summary, table, paired, traces = [], [], [], []
    reference = {(r["Method_Key"], int(r["Seed"])): r for r in old}
    for method in methods:
        for selector, data in (("negative_tail_slack", old), ("smallest_5", rows)):
            group = [r for r in data if r["Method_Key"] == method]
            numeric = {"Method_Key": method, "Greedy_Selection": selector, "Seeds": len(group)}
            pretty = {"OBJ_Ratio_SC_P": f"{int(method[1:4])/100:g}:{int(method[5:8])/100:g}",
                      "Method": "HRL", "Greedy_Selection": selector}
            for field in fields:
                values = [float(r[field]) for r in group]
                mean, std = statistics.fmean(values), statistics.pstdev(values)
                numeric[field + "_Mean"], numeric[field + "_Std"] = mean, std
                pretty["OBJ" if field == "Configured_OBJ" else TABLE_LABELS.get(field, field)] = f"{mean:.2f}({std:.2f})"
            summary.append(numeric)
            table.append(pretty)
        for row in [r for r in rows if r["Method_Key"] == method]:
            prior = reference[method, int(row["Seed"])]
            paired.append({"Method_Key": method, "Seed": row["Seed"],
                **{"Delta_" + f: float(row[f]) - float(prior[f]) for f in fields},
                "Old_OBJ": prior["Configured_OBJ"], "New_OBJ": row["Configured_OBJ"],
                "OBJ_Improvement_Pct": 100 * (1 - float(row["Configured_OBJ"]) / float(prior["Configured_OBJ"]))})
            steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, method)
            traces.extend({"Method_Key": method, "Seed": row["Seed"], **step} for step in steps)
        before, after = summary[-2:]
        improvement = 100 * (1 - after["Configured_OBJ_Mean"] / before["Configured_OBJ_Mean"])
        print(f"[SUMMARY] {method}: OBJ {before['Configured_OBJ_Mean']:.2f} -> "
              f"{after['Configured_OBJ_Mean']:.2f} ({improvement:+.2f}% improvement)", flush=True)
    write_csv(root / "summary_statistics.csv", summary)
    write_csv(root / "comparison_table.csv", table)
    write_csv(root / "paired_differences.csv", paired)
    write_csv(root / "all_step_results.csv", traces)
    (root / "README.md").write_text(
        "# Frozen-HRL Greedy candidate selection comparison\n\n"
        f"{len(methods)} existing HRL checkpoints, Baseline seeds {seeds}, {horizon} arrivals. "
        "Reuse original negative-tail-slack results; only smallest-five cases are simulated. "
        "Both use HRL_MAIN, CPU, deterministic per-arrival decisions, referencePPO, relocation 50x50. "
        "No training, Gantt, YAML change or production scheduling code change.\n\n"
        "Test-only override: rank all buffer jobs by the SAME earliest-machine-free-time tail slack, "
        "preserve buffer order for ties, choose up to five regardless of slack sign. "
        "Apply this to both action availability and actual release. Therefore the frozen policy "
        "may choose different actions; this is deployment ablation, not retraining or action replay. "
        "Per-run selection audits record actual Greedy release job IDs and pre-release slacks.\n\n"
        "SC=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; compare configured OBJ only within the SAME ratio. "
        "All raw metrics, cross-weight objectives, requested/executed action counts, per-step logs "
        "and population standard deviations are retained. Paired deltas are new minus old. "
        "Positive OBJ_Improvement_Pct means improvement. Original reference paths remain intact.\n",
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--methods", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or len(args.methods) != len(set(args.methods)):
        parser.error("Use nonempty unique seeds and methods")
    methods = {key: METHODS[key] for key in args.methods}
    values, paths, fingerprints, old, horizon = load_source(args.source_root.resolve(), args.seeds, methods)
    print(f"[PREFLIGHT] {len(old)} paired reference cases and exact checkpoints verified", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    protocol = {"methods": methods, "seeds": args.seeds, "horizon": horizon,
                "greedy_selection": "smallest_tail_slack_up_to_5_no_cutoff", "relocation": [50, 50],
                "device": "cpu", "decision_interval": 1, "retraining": False}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["inputs_sha256"] != fingerprints or previous["protocol"] != protocol:
            raise ValueError("Inputs/protocol changed; use a new directory")
        if not (args.resume or args.report_only):
            raise FileExistsError("Existing experiment; use --resume")
    else:
        if args.resume or args.report_only or (root.exists() and any(root.iterdir())):
            raise FileExistsError("Expected a new empty experiment directory")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "config_snapshots": values,
            "source_root": str(args.source_root.resolve())}, indent=2), encoding="utf-8")
        write_csv(root / "original_results.csv", old)
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path) if results_path.exists() else []
    validate_new(rows, old, args.seeds, horizon, methods)
    if args.report_only:
        create_reports(root, rows, old, args.seeds, horizon, methods)
        return
    hrl_main, configs = import_project_modules(paths[args.methods[0]], "cpu")
    import torch
    import hrl_orchestrator
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base = copy.deepcopy(vars(configs))
    completed = {(r["Method_Key"], int(r["Seed"])) for r in rows}
    for method in methods:
        for seed in args.seeds:
            if (method, seed) in completed:
                continue
            print(f"[RUN {len(rows)+1}/{len(old)}] {method}/s{seed}", flush=True)
            audit = []
            with min5_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
                row = run_case(hrl_main, configs, base, values[method], paths[method], root,
                               method, seed, horizon, 50, 50)
            audit_path = root / "selection_audits" / f"{method}_s{seed}.csv"
            write_csv(audit_path, audit)
            row.update({"Greedy_Selection": protocol["greedy_selection"],
                        "Selection_Audit_Path": str(audit_path), "Greedy_Release_Queries": len(audit),
                        "Greedy_Positive_Slack_Jobs": sum(r["Selected_Positive"] for r in audit),
                        "Greedy_Zero_Slack_Jobs": sum(r["Selected_Zero"] for r in audit)})
            validate_new([*rows, row], old, args.seeds, horizon, methods)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] {method}/s{seed}: MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed during evaluation: {name}")
    create_reports(root, rows, old, args.seeds, horizon, methods)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
