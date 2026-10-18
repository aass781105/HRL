"""Frozen original 50/50 HRL: one smallest-tail-slack job, regardless of sign."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, TABLE_LABELS, import_project_modules, inspect_run,
    read_csv, run_case, sha256, validate_results, write_csv,
)
from analysis.run_greedy_min5_comparison import ranked_buffer

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
OUTPUT = ROOT / "analysis_results/greedy_min1_baseline_S050_P050_5s_20261016"
METHODS = {"s050p050": "Original HRL S50/P50"}
SEEDS = [1, 2, 3, 4, 5]


def verify_selection_only_change(path, historical_hash):
    """Reverse only the known optional-selector patch in memory and hash it."""
    changes = {
        "params.py": [(
            "parser.add_argument('--greedy_buffer_selection', type=str, default='negative_tail_slack',\n"
            "                    choices=['negative_tail_slack', 'min_tail_slack'],\n"
            "                    help='Greedy selects at most five jobs: negative_tail_slack requires tail slack < 0; min_tail_slack takes the smallest values regardless of sign.')\n", "")],
        "hrl_orchestrator.py": [(
            '        """Select up to five buffer jobs under the configured tail-slack rule.\n',
            '        """Select up to five buffer jobs with strictly negative tail slack.\n'), (
            '        buffer order. By default only negative values qualify; min_tail_slack\n'
            '        admits the smallest values regardless of sign.\n',
            '        buffer order. The most negative-slack jobs are selected first.\n'), (
            '        selection = getattr(configs, "greedy_buffer_selection", "negative_tail_slack")\n'
            '        if selection not in {"negative_tail_slack", "min_tail_slack"}:\n'
            '            raise ValueError(f"Unknown greedy_buffer_selection: {selection}")\n', ""), (
            '            if selection == "min_tail_slack" or slack < GREEDY_TAIL_SLACK_THRESHOLD\n',
            '            if slack < GREEDY_TAIL_SLACK_THRESHOLD\n'), (
            '        Greedy always selects at most five buffer orders under the configured\n'
            '        tail-slack selection rule; ``select_buffer=False`` cannot bypass it.\n',
            '        Greedy always selects at most five buffer orders with strictly negative\n'
            '        slack at the configured tail reference; ``select_buffer=False`` cannot\n'
            '        bypass this contract.\n')],
    }
    if path.name not in changes:
        raise ValueError(f"Unexpected changed core file: {path.name}")
    original = path.read_bytes()
    replacements = changes[path.name]
    for endings in itertools.product(("\n", "\r\n"), repeat=len(replacements)):
        candidate = original
        for (current, previous), ending in zip(replacements, endings):
            pattern = re.escape(current.encode()).replace(b"\\\n", b"\r?\n")
            replacement = previous.replace("\n", ending).encode()
            candidate, count = re.subn(pattern, lambda _: replacement, candidate)
            if count != 1:
                raise ValueError(f"Known selector patch not found exactly once: {path.name}")
        if hashlib.sha256(candidate).hexdigest() == historical_hash:
            return
    raise ValueError(f"Changes exceed the optional-selector patch: {path.name}")


def select_min1(orch, t_now=None):
    return [job for _, job in ranked_buffer(orch, t_now)[:1]]


@contextmanager
def min1_selection(cls, audit):
    original = cls.event_release_and_reschedule

    def release(orch, t_e, *args, **kwargs):
        if kwargs.get("lower_method") != "greedy_insertion":
            return original(orch, t_e, *args, **kwargs)
        reference = orch.tail_slack_reference_time(t_e)
        ranked = ranked_buffer(orch, t_e)
        chosen = ranked[:1]
        result = original(orch, t_e, *args, **kwargs)
        expected = [int(job.job_id) for _, job in chosen]
        if result["released_job_ids"] != expected:
            raise ValueError("Actual Greedy release differs from the single smallest-slack job")
        audit.append({"Time": float(t_e), "Tail_Reference_Time": reference,
            "Buffer_Before": len(ranked), "Selected_Count": len(chosen),
            "Selected_Job_IDs": json.dumps(expected),
            "Selected_Tail_Slacks": json.dumps([slack for slack, _ in chosen]),
            "Buffer_Min_Tail_Slack": ranked[0][0] if ranked else "",
            "Selected_Negative": sum(s < 0 for s, _ in chosen),
            "Selected_Zero": sum(s == 0 for s, _ in chosen),
            "Selected_Positive": sum(s > 0 for s, _ in chosen)})
        return result

    with patch.object(cls, "greedy_buffer_candidates", select_min1), \
            patch.object(cls, "event_release_and_reschedule", release):
        yield


def load_inputs():
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    protocol = historical["protocol"]
    if (protocol["seeds"], protocol["device"], protocol["decision_interval"], protocol["greedy_swap"]) != (SEEDS, "cpu", 1, [50, 50]):
        raise ValueError("Historical evaluation protocol differs")
    fingerprints, compatibility = {}, []
    for name in CORE_FILES:
        digest = sha256(ROOT / name)
        if digest != historical["inputs_sha256"][name]:
            verify_selection_only_change(ROOT / name, historical["inputs_sha256"][name])
            compatibility.append(name)
        fingerprints[name] = digest
    values = copy.deepcopy(historical["yaml_configs"]["s050p050"])
    values["greedy_buffer_selection"] = "negative_tail_slack"
    if not values["hl_ppo_model_path"].endswith("HLPPO_baseline_S050_P050_bufP.pth"):
        raise ValueError("Expected original checkpoint, not the newly named min5 model")
    for field in ("hl_ppo_model_path", "ll_ppo_model_path"):
        path = ROOT / values[field]
        digest = sha256(path)
        if digest != historical["inputs_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Checkpoint changed: {field}")
        fingerprints[str(path)] = digest
    old = [r for r in read_csv(SOURCE / "all_seed_results.csv") if r["Method_Key"] == "s050p050"]
    horizon = int(protocol["horizon"])
    validate_results(old, SEEDS, horizon, complete=True, methods=METHODS)
    config_path = Path(old[0]["Config_Path"])
    for path in (config_path, SOURCE / "manifest.json", SOURCE / "all_seed_results.csv", Path(__file__),
                 ROOT / "analysis/run_greedy_min5_comparison.py", ROOT / "analysis/run_baseline_sensitivity.py",
                 ROOT / "analysis/run_mch2_r3_comparison.py"):
        fingerprints[str(path.resolve())] = sha256(path)
    return values, config_path, fingerprints, old, horizon, compatibility


def validate(rows, old, horizon, complete=False):
    validate_results(rows, SEEDS, horizon, complete=complete, methods=METHODS)
    prior = {int(r["Seed"]): r for r in old}
    for row in rows:
        for field in ("Checkpoint_Path", "Environment_SHA256"):
            if row[field] != prior[int(row["Seed"])][field]:
                raise ValueError(f"Paired {field} mismatch")
        if row["Greedy_Selection"] != "single_min_tail_slack_no_cutoff":
            raise ValueError("Wrong Greedy selector")
        audit = read_csv(row["Selection_Audit_Path"]) if int(row["Greedy_Audit_Count"]) else []
        if len(audit) != int(row["Greedy_Audit_Count"]):
            raise ValueError("Missing Greedy selection audit")
        for call in audit:
            slacks = json.loads(call["Selected_Tail_Slacks"])
            if len(slacks) != min(1, int(call["Buffer_Before"])) or int(call["Selected_Count"]) != len(slacks):
                raise ValueError("Greedy released more or fewer than one available job")
            if slacks and slacks[0] != float(call["Buffer_Min_Tail_Slack"]):
                raise ValueError("Selected job is not the minimum-slack job")


def reports(root, rows, old, horizon):
    validate(rows, old, horizon, complete=True)
    fields = (*METRICS, "Configured_OBJ")
    numeric, table = [], []
    for label, group in (("negative_tail_slack_max5", old), ("single_min_tail_slack_no_cutoff", rows)):
        summary = {"Greedy_Selection": label, "Seeds": len(group)}
        pretty = {"OBJ_Ratio_SC_P": "0.5:0.5", "Greedy_Selection": label}
        for field in fields:
            data = [float(r[field]) for r in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            summary[field + "_Mean"], summary[field + "_Std"] = mean, std
            pretty["OBJ" if field == "Configured_OBJ" else TABLE_LABELS.get(field, field)] = f"{mean:.2f}({std:.2f})"
        numeric.append(summary)
        table.append(pretty)
    prior = {int(r["Seed"]): r for r in old}
    paired, steps = [], []
    for row in rows:
        reference = prior[int(row["Seed"])]
        paired.append({"Seed": row["Seed"], "Old_OBJ": reference["Configured_OBJ"],
            "New_OBJ": row["Configured_OBJ"],
            **{"Delta_" + f: float(row[f]) - float(reference[f]) for f in fields},
            "OBJ_Improvement_Pct": 100 * (1 - float(row["Configured_OBJ"]) / float(reference["Configured_OBJ"]))})
        records, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s050p050")
        steps.extend({"Seed": row["Seed"], **record} for record in records)
    write_csv(root / "summary_statistics.csv", numeric)
    write_csv(root / "comparison_table.csv", table)
    write_csv(root / "paired_differences.csv", paired)
    write_csv(root / "all_step_results.csv", steps)
    (root / "README.md").write_text(
        "# Original S50/P50 HRL with single-job Greedy admission\n\n"
        "Five new Baseline simulations, seeds 1-5, compared with five cached original HRL cases. "
        "Use the original HLPPO_baseline_S050_P050_bufP.pth, not the min5 checkpoint. "
        "HRL_MAIN, 160 arrivals, per-arrival deterministic decisions, referencePPO, CPU, one Torch "
        "thread, Greedy OP relocation 50x50. No training, Gantt or YAML changes.\n\n"
        "Test-only Greedy selector takes exactly one buffer job with the smallest tail slack, "
        "regardless of sign, preserving buffer order for ties. Empty buffer returns no job. "
        "The same override governs the action mask and actual release; PPO and HOLD remain unchanged. "
        "This is frozen-policy deployment ablation, not retraining or fixed action replay. "
        "All actual Greedy calls record pre-release machine-tail reference, selected ID and slack.\n\n"
        "Historical core differences are accepted only if reversing the exact optional-selector "
        "patch IN MEMORY reproduces the historical raw file hashes. No source files are reverted. "
        "Checkpoint and environment hashes must match; current input hashes are also retained.\n\n"
        "SC=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; OBJ=.5*SC+.5*P. "
        "All raw metrics and cross-weight objectives are retained. Tables use mean(population std). "
        "Paired deltas are new minus old; positive improvement means lower OBJ. Requested and "
        "executed action counts, final forced release and terminal cleanup are separate.\n",
        encoding="utf-8")
    print(f"[SUMMARY] OBJ {numeric[0]['Configured_OBJ_Mean']:.2f} -> {numeric[1]['Configured_OBJ_Mean']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    values, config_path, fingerprints, old, horizon, compatibility = load_inputs()
    print(f"[PREFLIGHT] Five original 50/50 references and checkpoints verified; "
          f"selector-only compatible files: {compatibility}", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    protocol = {"seeds": SEEDS, "horizon": horizon, "method": "s050p050", "device": "cpu",
                "decision_interval": 1, "greedy_max_orders": 1, "greedy_slack_cutoff": None,
                "relocation": [50, 50], "retraining": False}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol or manifest["inputs_sha256"] != fingerprints:
            raise ValueError("Inputs/protocol changed; use a new output root")
        if not (args.resume or args.report_only):
            raise FileExistsError("Existing experiment; use --resume")
    else:
        if args.resume or args.report_only or (root.exists() and any(root.iterdir())):
            raise FileExistsError("Expected new empty experiment directory")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "config_snapshot": values,
            "historical_selector_only_compatibility": compatibility, "source_root": str(SOURCE)}, indent=2), encoding="utf-8")
        write_csv(root / "original_results.csv", old)
    results_path = root / "all_seed_results.csv"
    rows = read_csv(results_path) if results_path.exists() else []
    validate(rows, old, horizon)
    if not args.report_only:
        hrl_main, configs = import_project_modules(config_path, "cpu")
        import torch
        import hrl_orchestrator
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        base = copy.deepcopy(vars(configs))
        completed = {int(r["Seed"]) for r in rows}
        for seed in SEEDS:
            if seed in completed:
                continue
            print(f"[RUN {len(rows)+1}/5] original S50/P50 min1/s{seed}", flush=True)
            audit = []
            with min1_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit):
                row = run_case(hrl_main, configs, base, values, config_path, root, "s050p050", seed, horizon, 50, 50)
            path = root / "selection_audits" / f"s050p050_s{seed}.csv"
            write_csv(path, audit)
            row.update({"Greedy_Selection": "single_min_tail_slack_no_cutoff", "Greedy_Max_Orders": 1,
                        "Selection_Audit_Path": str(path), "Greedy_Audit_Count": len(audit),
                        "Greedy_Positive_Slack_Jobs": sum(r["Selected_Positive"] for r in audit),
                        "Greedy_Zero_Slack_Jobs": sum(r["Selected_Zero"] for r in audit)})
            validate([*rows, row], old, horizon)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Evaluation input changed: {name}")
    reports(root, rows, old, horizon)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
