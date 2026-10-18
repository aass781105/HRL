"""Original 50/50 HRL: independently insert each top-five job, commit best MK+TD."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.run_baseline_sensitivity import (
    CORE_FILES, METRICS, TABLE_LABELS, import_project_modules, inspect_run,
    read_csv, run_case, sha256, validate_results, write_csv,
)
from analysis.run_greedy_min1_comparison import verify_selection_only_change
from analysis.run_greedy_min5_comparison import ranked_buffer

SOURCE = ROOT / "analysis_results/sensitivity_baseline_buf0_4models_5s_relocation50x50_20261015"
MIN1 = ROOT / "analysis_results/greedy_min1_baseline_S050_P050_5s_20261016"
OUTPUT = ROOT / "analysis_results/greedy_best1of5_no_relocation_S050_P050_5s_20261016"
METHODS = {"s050p050": "Original HRL S50/P50"}
SEEDS = [1, 2, 3, 4, 5]
NO_SEARCH = dict(greedy_variant="baseline", greedy_swap_candidates=0, greedy_swap_passes=0,
                 greedy_relocation_candidates=0, greedy_relocation_passes=0)


def restore_release_limit_patch(path, expected):
    """Reconstruct the previous min1 experiment's code in memory, never on disk."""
    changes = {
        "params.py": [(
            "parser.add_argument('--greedy_max_orders_per_release', type=int, default=5,\n"
            "                    choices=range(1, 6),\n"
            "                    help='Maximum buffer jobs released by each Greedy action (1-5).')\n", "")],
        "hrl_orchestrator.py": [(
            "        admits the smallest values regardless of sign. The configured release\n"
            "        limit defaults to five and may be reduced to one.\n",
            "        admits the smallest values regardless of sign.\n"), (
            '        limit = getattr(configs, "greedy_max_orders_per_release", GREEDY_MAX_ORDERS_PER_RELEASE)\n'
            '        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= GREEDY_MAX_ORDERS_PER_RELEASE:\n'
            '            raise ValueError("greedy_max_orders_per_release must be an integer from 1 to 5")\n', ""), (
            "        ][:limit]\n", "        ][:GREEDY_MAX_ORDERS_PER_RELEASE]\n")],
    }
    if path.name not in changes:
        raise ValueError(f"Unexpected changed core: {path.name}")
    for endings in itertools.product(("\n", "\r\n"), repeat=len(changes[path.name])):
        candidate = path.read_bytes()
        for (current, previous), ending in zip(changes[path.name], endings):
            pattern = re.escape(current.encode()).replace(b"\\\n", b"\r?\n")
            candidate, count = re.subn(pattern, lambda _: previous.replace("\n", ending).encode(), candidate)
            if count != 1:
                raise ValueError(f"Known release-limit patch not found: {path.name}")
        if hashlib.sha256(candidate).hexdigest() == expected:
            return candidate
    raise ValueError(f"Core changes exceed release-limit config support: {path.name}")


def select_pool(orch, t_now=None):
    return [job for _, job in ranked_buffer(orch, t_now)[:5]]


def clone_for_trial(orch):
    shared = [getattr(orch, name, None) for name in ("_ppo", "generator", "select_from_buffer")]
    return copy.deepcopy(orch, {id(value): value for value in shared if value is not None})


@contextmanager
def best1of5_selection(cls, audit, config):
    original = cls.event_release_and_reschedule
    query_id = 0

    def release(orch, t_e, *args, **kwargs):
        nonlocal query_id
        if kwargs.get("lower_method") != "greedy_insertion":
            return original(orch, t_e, *args, **kwargs)
        pool = ranked_buffer(orch, t_e)[:5]
        if not pool:
            with patch.dict(vars(config), NO_SEARCH):
                return original(orch, t_e, *args, **kwargs)
        query_id += 1
        started = time.perf_counter()
        reference = orch.tail_slack_reference_time(t_e)
        best, best_result, best_score = None, None, math.inf
        records = []
        before_count = orch._release_count
        for rank, (slack, job) in enumerate(pool, 1):
            trial = clone_for_trial(orch)
            selected = next(item for item in trial.buffer if int(item.job_id) == int(job.job_id))
            trial.greedy_buffer_candidates = lambda t_now=None, chosen=selected: [chosen]
            trial_started = time.perf_counter()
            with patch.dict(vars(config), NO_SEARCH):
                result = original(trial, t_e, *args, **kwargs)
            del trial.__dict__["greedy_buffer_candidates"]
            if result["released_job_ids"] != [int(job.job_id)]:
                raise ValueError("Trial must insert exactly its one candidate")
            if trial._release_count != before_count + 1:
                raise ValueError("Candidate trials were not independent")
            mk = float(trial.current_plan_makespan(t_e))
            td = float(result["sub_tardiness"])
            score = mk + td
            if not math.isfinite(score):
                raise ValueError("Nonfinite candidate MK+TD")
            records.append({"Query_ID": query_id, "Time": float(t_e), "Tail_Reference_Time": reference,
                "Buffer_Before": len(orch.buffer), "Candidate_Count": len(pool), "Candidate_Rank": rank,
                "Candidate_Job_ID": int(job.job_id), "Tail_Slack": slack, "Candidate_MK": mk,
                "Candidate_TD": td, "Score_MK_Plus_TD": score,
                "Trial_Time_Sec": time.perf_counter() - trial_started, "Selected": 0})
            if score < best_score:
                best, best_result, best_score = trial, result, score
        winner = next(i for i, record in enumerate(records) if record["Candidate_Job_ID"] == best_result["released_job_ids"][0])
        records[winner]["Selected"] = 1
        elapsed = time.perf_counter() - started
        timings = dict(getattr(best, "_last_batch_timings", {}))
        timings["t_greedy"] = elapsed
        best._last_batch_timings = timings
        # Only the winning branch becomes real; losing trials never mutate orch.
        orch.__dict__.clear()
        orch.__dict__.update(best.__dict__)
        audit.extend(records)
        return best_result

    with patch.object(cls, "greedy_buffer_candidates", select_pool), \
            patch.object(cls, "event_release_and_reschedule", release):
        yield


def load_inputs():
    historical = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    previous = json.loads((MIN1 / "manifest.json").read_text(encoding="utf-8"))
    runner = ROOT / "analysis/run_greedy_min1_comparison.py"
    if sha256(runner) != previous["inputs_sha256"][str(runner)]:
        raise ValueError("Historical selector verifier changed")
    protocol = historical["protocol"]
    if (protocol["seeds"], protocol["device"], protocol["decision_interval"], protocol["greedy_swap"]) != (SEEDS, "cpu", 1, [50, 50]):
        raise ValueError("Reference evaluation protocol differs")
    fingerprints, compatibility = {}, []
    for name in CORE_FILES:
        digest = sha256(ROOT / name)
        old_digest = historical["inputs_sha256"][name]
        if digest != old_digest:
            restored = restore_release_limit_patch(ROOT / name, previous["inputs_sha256"][name])
            verify_selection_only_change(SimpleNamespace(name=Path(name).name, read_bytes=lambda b=restored: b), old_digest)
            compatibility.append(name)
        fingerprints[name] = digest
    values = copy.deepcopy(historical["yaml_configs"]["s050p050"])
    values.update(NO_SEARCH, greedy_buffer_selection="min_tail_slack", greedy_max_orders_per_release=1)
    if not values["hl_ppo_model_path"].endswith("HLPPO_baseline_S050_P050_bufP.pth"):
        raise ValueError("Expected original 50/50 checkpoint")
    for key in ("hl_ppo_model_path", "ll_ppo_model_path"):
        path = ROOT / values[key]
        if sha256(path) != historical["inputs_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError("Checkpoint changed")
        fingerprints[str(path)] = sha256(path)
    old = [r for r in read_csv(SOURCE / "all_seed_results.csv") if r["Method_Key"] == "s050p050"]
    min1 = read_csv(MIN1 / "all_seed_results.csv")
    horizon = int(protocol["horizon"])
    validate_results(old, SEEDS, horizon, complete=True, methods=METHODS)
    validate_results(min1, SEEDS, horizon, complete=True, methods=METHODS)
    reference = {int(r["Seed"]): r for r in old}
    for row in min1:
        for key in ("Checkpoint_Path", "Environment_SHA256"):
            if row[key] != reference[int(row["Seed"])][key]:
                raise ValueError(f"min1 reference mismatch: {key}")
    config_path = Path(old[0]["Config_Path"])
    for path in (config_path, SOURCE / "manifest.json", SOURCE / "all_seed_results.csv",
                 MIN1 / "manifest.json", MIN1 / "all_seed_results.csv", Path(__file__), runner,
                 ROOT / "analysis/run_greedy_min5_comparison.py", ROOT / "analysis/run_baseline_sensitivity.py",
                 ROOT / "analysis/run_mch2_r3_comparison.py"):
        fingerprints[str(path.resolve())] = sha256(path)
    return values, config_path, fingerprints, old, min1, horizon, compatibility


def validate(rows, old, horizon, complete=False):
    validate_results(rows, SEEDS, horizon, complete=complete, methods=METHODS)
    reference = {int(r["Seed"]): r for r in old}
    for row in rows:
        for field in ("Checkpoint_Path", "Environment_SHA256"):
            if row[field] != reference[int(row["Seed"])][field]:
                raise ValueError(f"Paired {field} mismatch")
        if row["Greedy_Selection"] != "best_mk_td_of_top5_independent_single_inserts" or row["Local_Search_Operator"] != "none":
            raise ValueError("Wrong Greedy protocol")
        if int(row["Greedy_Swap_Candidates"]) or int(row["Greedy_Swap_Passes"]):
            raise ValueError("Relocation must be disabled")
        audit = read_csv(row["Candidate_Audit_Path"]) if int(row["Greedy_Trial_Count"]) else []
        if len(audit) != int(row["Greedy_Trial_Count"]):
            raise ValueError("Missing trial audit")
        groups = {}
        for record in audit:
            groups.setdefault(int(record["Query_ID"]), []).append(record)
            if not math.isclose(float(record["Score_MK_Plus_TD"]), float(record["Candidate_MK"]) + float(record["Candidate_TD"]), abs_tol=1e-6):
                raise ValueError("Incorrect candidate score")
        if len(groups) != int(row["Executed_Greedy_Count"]):
            raise ValueError("Trial queries do not match real Greedy actions")
        for group in groups.values():
            if len(group) != min(5, int(group[0]["Buffer_Before"])):
                raise ValueError("Incomplete top-five candidate pool")
            if [int(r["Candidate_Rank"]) for r in group] != list(range(1, len(group)+1)):
                raise ValueError("Invalid candidate ordering")
            if [float(r["Tail_Slack"]) for r in group] != sorted(float(r["Tail_Slack"]) for r in group):
                raise ValueError("Pool not ranked by tail slack")
            selected = [r for r in group if int(r["Selected"])]
            expected = min(group, key=lambda r: float(r["Score_MK_Plus_TD"]))
            if len(selected) != 1 or selected[0]["Candidate_Job_ID"] != expected["Candidate_Job_ID"]:
                raise ValueError("Did not commit the best MK+TD candidate")


def reports(root, rows, old, min1, horizon):
    validate(rows, old, horizon, complete=True)
    fields = (*METRICS, "Configured_OBJ")
    numeric, table, paired, traces = [], [], [], []
    for label, group in (("negative_slack_max5_relocation50x50", old),
                         ("smallest_slack_min1_relocation50x50", min1),
                         ("best1of5_MKplusTD_no_relocation", rows)):
        summary = {"Method": label, "Seeds": len(group)}
        pretty = {"OBJ_Ratio_SC_P": "0.5:0.5", "Method": label}
        for field in fields:
            data = [float(r[field]) for r in group]
            mean, std = statistics.fmean(data), statistics.pstdev(data)
            summary[field+"_Mean"], summary[field+"_Std"] = mean, std
            pretty["OBJ" if field == "Configured_OBJ" else TABLE_LABELS.get(field, field)] = f"{mean:.2f}({std:.2f})"
        numeric.append(summary)
        table.append(pretty)
    for label, group in (("original_negative_max5", old), ("min1_relocation50x50", min1)):
        reference = {int(r["Seed"]): r for r in group}
        for row in rows:
            prior = reference[int(row["Seed"])]
            paired.append({"Reference": label, "Seed": row["Seed"], "Old_OBJ": prior["Configured_OBJ"],
                "New_OBJ": row["Configured_OBJ"], **{"Delta_"+f: float(row[f])-float(prior[f]) for f in fields},
                "OBJ_Improvement_Pct": 100*(1-float(row["Configured_OBJ"])/float(prior["Configured_OBJ"]))})
    for row in rows:
        steps, _, _, _ = inspect_run(row["Output_Dir"], horizon, "s050p050")
        traces.extend({"Seed": row["Seed"], **record} for record in steps)
    write_csv(root / "summary_statistics.csv", numeric)
    write_csv(root / "comparison_table.csv", table)
    write_csv(root / "paired_differences.csv", paired)
    write_csv(root / "all_step_results.csv", traces)
    (root / "README.md").write_text(
        "# Original 50/50 HRL: best single insertion among five smallest-slack jobs\n\n"
        "Five new Baseline runs, seeds 1-5, same original S050/P050 bufP checkpoint, HRL_MAIN, "
        "160 arrivals, per-arrival deterministic upper/lower decisions, referencePPO, CPU and "
        "one Torch thread. Both five-case historical comparators are reused, not rerun.\n\n"
        "When Greedy is selected, rank all buffer jobs by the existing earliest-machine-free-time "
        "tail slack, regardless of sign. For up to five candidates, independently clone the SAME "
        "pre-release scheduling state, sharing only read-only policy/generator references. "
        "Insert one whole candidate job with the existing baseline greedy OP insertion primitive. "
        "No relocation, swap, repair, or joint five-job insertion. Commit only the best branch, "
        "once; all non-selected jobs stay in buffer. Masks use nonempty candidate availability. "
        "Equal scores retain tail-slack/buffer order. PPO and HOLD are unchanged.\n\n"
        "Outer score is absolute resulting MK + planned TD of pre-release scheduled jobs and the "
        "one inserted job. Previously pruned historical TD is a common constant and is omitted. "
        "Unselected buffer jobs are not assigned hypothetical completion times or TD. This may "
        "favor an easier candidate over the most urgent job. Final run TD/SC/OBJ still cover the "
        "complete simulation, including forced final release/cleanup.\n\n"
        "SC=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; OBJ=.5*SC+.5*P. "
        "All raw metrics, five cross-weight objectives, requested/executed choices, candidate "
        "scores and selection audits are retained. Summary uses mean(population std). "
        "Two documented selector-config patches are reversed IN MEMORY to verify old core "
        "hashes; source files/YAML/checkpoints are never changed. This is frozen-policy testing, "
        "not retraining, action replay or an isolated test of relocation alone.\n",
        encoding="utf-8")
    print(f"[SUMMARY] OBJ original={numeric[0]['Configured_OBJ_Mean']:.2f} "
          f"min1={numeric[1]['Configured_OBJ_Mean']:.2f} new={numeric[2]['Configured_OBJ_Mean']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    values, config_path, fingerprints, old, min1, horizon, compatibility = load_inputs()
    print(f"[PREFLIGHT] Five old + five min1 references verified; compatible core: {compatibility}", flush=True)
    if args.preflight:
        return
    root = args.output_root.resolve()
    protocol = {"seeds": SEEDS, "horizon": horizon, "method": "s050p050", "device": "cpu",
                "decision_interval": 1, "candidate_pool_max": 5, "committed_jobs_max": 1,
                "candidate_score": "MK+TD", "relocation": [0, 0], "retraining": False}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["protocol"] != protocol or previous["inputs_sha256"] != fingerprints:
            raise ValueError("Inputs changed; choose another output root")
        if not (args.resume or args.report_only):
            raise FileExistsError("Existing experiment; use --resume")
    else:
        if args.resume or args.report_only or (root.exists() and any(root.iterdir())):
            raise FileExistsError("Expected a new empty output root")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "inputs_sha256": fingerprints, "config_snapshot": values,
            "historical_selector_only_compatibility": compatibility,
            "original_source": str(SOURCE), "min1_source": str(MIN1)}, indent=2), encoding="utf-8")
        write_csv(root / "original_results.csv", old)
        write_csv(root / "min1_reference_results.csv", min1)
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
            print(f"[RUN {len(rows)+1}/5] original 50/50 best1of5 no-relocation/s{seed}", flush=True)
            audit = []
            with best1of5_selection(hrl_orchestrator.GlobalTimelineOrchestrator, audit, configs):
                row = run_case(hrl_main, configs, base, values, config_path, root, "s050p050", seed, horizon, 0, 0)
            path = root / "candidate_audits" / f"s050p050_s{seed}.csv"
            write_csv(path, audit)
            selected = [r for r in audit if r["Selected"]]
            row.update({"Greedy_Selection": "best_mk_td_of_top5_independent_single_inserts",
                        "Local_Search_Operator": "none", "Greedy_Variant": "baseline",
                        "Candidate_Audit_Path": str(path), "Greedy_Trial_Count": len(audit),
                        "Greedy_Positive_Slack_Jobs": sum(r["Tail_Slack"] > 0 for r in selected),
                        "Greedy_Nonfirst_Rank_Selections": sum(r["Candidate_Rank"] > 1 for r in selected)})
            validate([*rows, row], old, horizon)
            rows.append(row)
            write_csv(results_path, rows)
            print(f"[DONE] seed={seed} MK={row['Makespan']:.2f} TD={row['Tardiness']:.2f} "
                  f"SC={row['Stability_Cost']:.2f} OBJ={row['Configured_OBJ']:.2f} "
                  f"H/P/G={row['HOLD_Count']}/{row['PPO_Count']}/{row['Greedy_Count']} "
                  f"trials={len(audit)} time={row['Elapsed_Time_Sec']:.1f}s", flush=True)
    for name, expected in fingerprints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input changed during evaluation: {name}")
    reports(root, rows, old, min1, horizon)
    print(f"[RESULTS] {results_path}", flush=True)


if __name__ == "__main__":
    main()
