"""Poll, test, audit Greedy recovery, then start the eligible training branch."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from statistics import mean
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from compare_hl_due_date_smoke import read_reference_schedule, SCENARIOS


SOURCE = "HLPPO_DueChange_8to12_State44_g1_l098"
SOURCE_OLD = "HLPPO_DueChange_8to12_State44"
TARGET_6TO10 = "HLPPO_DueChange_6to10_State44_g1_l098"
TARGET_STATE45 = "HLPPO_DueChange_8to12_State45_g1_l098"
OLD = ROOT / "analysis_results" / "HLPPO_DueChange_8to12_State44_test_seed1to10"
WEIGHTS = ROOT / "trained_weights" / "high_level"
TRAIN_LOGS = ROOT / "train_log" / "high_level"
SEEDS = tuple(range(1, 11))
CASES = {(scenario, seed) for scenario in SCENARIOS for seed in SEEDS}
METRICS = ("MK", "TD", "SC", "OBJ", "HOLD_Count", "PPO_Count", "Greedy_Count")
CHECKPOINT_LABELS = {"best_val": "state44_l098_best", "last": "state44_l098_last"}
MAX_REGRESSION = 0.03
TERMINAL = {"complete", "review_8to12", "review_greedy_diagnosis", "failed"}
TRAINING_BRANCHES = ("training_6to10", "training_8to12_state45")
REVIEW_MARKER = "codex_review_enabled"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def process_matches(pid, started):
    command = (
        f"try {{ $p = Get-Process -Id {pid} -ErrorAction Stop }} "
        "catch { if ($_.FullyQualifiedErrorId -like 'NoProcessFoundForGivenId,*') { exit 0 }; throw }; "
        "$p.StartTime.ToUniversalTime().Ticks"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
    )
    return result.stdout.strip() == str(started)


def source_finished(started):
    # Windows DateTime ticks count from 0001-01-01 rather than the Unix epoch.
    since = (started - 621355968000000000) / 10_000_000
    last = WEIGHTS / f"{SOURCE}_last.pth"
    best = WEIGHTS / f"{SOURCE}_best_val.pth"
    metadata = WEIGHTS / f"{SOURCE}_checkpoints.json"
    train_csv = TRAIN_LOGS / f"train_log_{SOURCE}.csv"
    training_time = TRAIN_LOGS / f"time_{SOURCE}.txt"
    files = (last, best, metadata, train_csv, training_time)
    if not all(path.is_file() and path.stat().st_mtime >= since and path.stat().st_size > 0 for path in files):
        return False
    info = json.loads(metadata.read_text(encoding="utf-8"))
    rows = read_rows(train_csv)
    return ((info.get("Last") or {}).get("Update") == 300
            and isinstance(info.get("Best_Validation"), dict)
            and [int(row["Update"]) for row in rows] == list(range(1, 301)))


def index_results(path, method):
    results = {}
    for row in read_rows(path):
        if row["Method"] != method:
            continue
        key = row["Scenario"], int(row["Seed"])
        values = {metric: float(row[metric]) for metric in METRICS}
        if (key in results or (int(row["Decision_Interval"]), int(row["Arrivals"]), int(row["Due_Planned"]))
                != (1, 160, 40) or not all(isfinite(value) for value in values.values())):
            raise ValueError(f"Invalid or duplicate test result in {path}: {key}")
        results[key] = values
    if results.keys() != CASES:
        raise ValueError(f"Incomplete paired test set in {path}")
    return results


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_results(test_dir, result_dir, checkpoint, *, verify_timeline=True):
    previous = index_results(OLD / "comparison.csv", "state44")
    current = index_results(test_dir / "comparison.csv", CHECKPOINT_LABELS[checkpoint])
    if verify_timeline:
        for scenario, seed in CASES:
            if read_reference_schedule(OLD, scenario, seed, "hrl") != read_reference_schedule(
                    test_dir, scenario, seed, "hrl"):
                raise ValueError(f"Arrival or due-date timeline mismatch: {scenario} seed {seed}")
    summary, pairs = [], []
    for scenario, seed in sorted(CASES):
        key = scenario, seed
        row = dict(Scenario=scenario, Seed=seed)
        for metric in METRICS:
            row[f"Previous_{metric}"] = previous[key][metric]
            row[f"New_{metric}"] = current[key][metric]
            row[f"Delta_{metric}"] = current[key][metric] - previous[key][metric]
        pairs.append(row)
    for scenario in (*SCENARIOS, "overall"):
        selected = [row for row in pairs if scenario == "overall" or row["Scenario"] == scenario]
        row = dict(Scenario=scenario, N=len(selected))
        for metric in METRICS:
            for field in ("Previous", "New", "Delta"):
                key = f"{field}_{metric}"
                row[key] = mean(r[key] for r in selected)
        row["OBJ_Change_Pct"] = 100 * row["Delta_OBJ"] / row["Previous_OBJ"]
        summary.append(row)
    for name, rows in (("paired_metrics.csv", pairs), ("paired_summary.csv", summary)):
        write_rows(result_dir / name, rows)
    return summary


def select_checkpoint(summaries):
    # Choose one checkpoint for all cases; on ties retain best_val.
    def order(checkpoint):
        overall = next(row for row in summaries[checkpoint] if row["Scenario"] == "overall")
        return overall["New_OBJ"], checkpoint != "best_val"

    return min(CHECKPOINT_LABELS, key=order)


def must_review(summary):
    cutoff = summary["Previous_OBJ"] * (1 + MAX_REGRESSION)
    return summary["New_OBJ"] >= cutoff


@contextmanager
def run_lock(path):
    import msvcrt

    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def run_logged(python, args, path):
    with path.open("ab") as log:
        subprocess.run([str(python), "-u", *map(str, args)], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, creationflags=NO_WINDOW, check=True)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def set_status(directory, stage, **details):
    state = {"stage": stage, "time": now(), **details}
    temporary = directory / "status.json.tmp"
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(directory / "status.json")
    with (directory / "handoff.log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(state) + "\n")


def run_recovery_audit(args, state, details):
    directory = args.run_dir
    audit_dir = Path(state["audit_dir"]) if state.get("audit_dir") else None
    if audit_dir is None or not (audit_dir / "decision.json").is_file():
        audit_dir = directory / datetime.now().strftime("greedy_diagnosis_%Y%m%d_%H%M%S")
        set_status(directory, "diagnosing_greedy_recovery", **details, audit_dir=str(audit_dir))
        winner = details["selected_checkpoint"]
        run_logged(args.python, [
            "analysis/audit_state44_greedy_recovery.py", "--config", f"yaml_config/{SOURCE}.yml",
            "--weights", details["selected_weight"], "--old-weights", WEIGHTS / f"{SOURCE_OLD}_best_val.pth",
            "--source", details["test_dirs"][winner], "--output-dir", audit_dir,
            "--device", "cuda", "--workers", "5",
        ], directory / "greedy_diagnosis.log")
    decision = json.loads((audit_dir / "decision.json").read_text(encoding="utf-8"))
    if decision.get("decision") not in {"clear", "review", "state45"}:
        raise ValueError("Missing or invalid Greedy recovery audit decision")
    return audit_dir, decision


def training_route(details):
    decision = details["greedy_diagnosis"]["decision"]
    if decision == "review":
        return "review_greedy_diagnosis"
    if decision == "state45":
        return "training_8to12_state45"
    if decision == "clear":
        return "review_8to12" if details["regression_at_least_3_percent"] else "training_6to10"
    raise ValueError(f"Unknown Greedy recovery decision: {decision}")


def start_next_training(args, stage, details):
    directory = args.run_dir
    if stage == "training_8to12_state45":
        config = f"yaml_config/{TARGET_STATE45}.yml"
        training_overrides = []
    elif stage == "training_6to10":
        config = "yaml_config/HLPPO_DueChange_6to10.yml"
        training_overrides = ["--hl_ppo_gae_lambda", "0.98", "--hl_ppo_name", TARGET_6TO10]
    else:
        raise ValueError(f"Not a training branch: {stage}")

    set_status(directory, stage, **details, downstream_training=stage)
    run_logged(args.python, [
        "train_hl_ppo_gate.py", "--config", config, "--device", "cuda",
        *training_overrides, "--hl_ppo_resume_dir", directory / stage,
    ], directory / f"{stage}.log")
    set_status(directory, "complete", **details, downstream_training=stage)


def status_details(state):
    return {key: value for key, value in state.items() if key not in {"stage", "time", "downstream_training"}}


def approve_branch(directory, branch):
    with run_lock(directory / "handoff.lock") as acquired:
        if not acquired:
            raise ValueError("Windows handoff is busy; retry on the next check")
        state = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        if state["stage"] != "awaiting_codex_review" or branch != training_route(state):
            raise ValueError("No review is pending for the specified training branch")
        if state.get("recommended_training") != branch:
            raise ValueError("The approval does not match the recorded evaluation")
        set_status(directory, "codex_approved_training", **status_details(state))


def retry_process_check(directory, started):
    with run_lock(directory / "handoff.lock") as acquired:
        if not acquired:
            raise ValueError("A handoff is already running")
        state = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        if (state.get("stage") != "failed" or "in process_matches" not in state.get("error", "")
                or "CalledProcessError" not in state["error"]):
            raise ValueError("Only a failed process lookup can be reset by this command")
        if not source_finished(started):
            raise ValueError("The source run does not have complete update-300 artifacts")
        set_status(directory, "ready_for_evaluation", recovered_from=state["time"])


def handoff(args):
    directory = args.run_dir
    state_path = directory / "status.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("stage") in TERMINAL:
        return True
    if state.get("stage") == "awaiting_codex_review":
        return False
    if not source_finished(args.source_started):
        if process_matches(args.source_pid, args.source_started):
            set_status(directory, "waiting_for_8to12", pid=args.source_pid)
            return False
        set_status(directory, "failed", reason="Source process exited without a complete update-300 run")
        return True
    if state.get("stage") == "codex_approved_training" or (
            state.get("stage") in TRAINING_BRANCHES and state.get("recommended_training")):
        branch = state["recommended_training"]
        if branch not in TRAINING_BRANCHES or branch != training_route(state):
            raise ValueError("Invalid approved training branch")
        start_next_training(args, branch, status_details(state))
        return True

    test_dirs = dict(state.get("test_dirs", {}))
    summaries = {}
    for checkpoint, label in CHECKPOINT_LABELS.items():
        test_dir = Path(test_dirs[checkpoint]) if checkpoint in test_dirs else None
        if test_dir is None or not (test_dir / "comparison.csv").is_file():
            test_dir = directory / (f"test_8to12_{checkpoint}_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            test_dirs[checkpoint] = str(test_dir)
            set_status(directory, "evaluating_8to12", test_dirs=test_dirs, checkpoint=checkpoint)
            run_logged(args.python, [
                "analysis/compare_hl_due_date_smoke.py", "--config", f"yaml_config/{SOURCE}.yml",
                "--weights", WEIGHTS / f"{SOURCE}_{checkpoint}.pth", "--device", "cuda",
                "--output-dir", test_dir, "--model-label", label,
                "--test-seeds", *SEEDS, "--methods", "hrl", "--workers", "5", "--greedy-diagnostics",
            ], directory / f"evaluation_{checkpoint}.log")
        summaries[checkpoint] = compare_results(test_dir, test_dir, checkpoint)

    winner = select_checkpoint(summaries)
    summary = next(row for row in summaries[winner] if row["Scenario"] == "overall")
    write_rows(directory / "checkpoint_comparison.csv", [
        dict(Checkpoint=checkpoint, Selected=checkpoint == winner, **row)
        for checkpoint, rows in summaries.items() for row in rows
    ])
    for name in ("paired_metrics.csv", "paired_summary.csv"):
        copyfile(Path(test_dirs[winner]) / name, directory / name)
    details = {"test_dirs": test_dirs, "selected_checkpoint": winner,
               "selected_weight": str(WEIGHTS / f"{SOURCE}_{winner}.pth"),
               "old_obj": summary["Previous_OBJ"], "new_obj": summary["New_OBJ"],
               "obj_change_pct": summary["OBJ_Change_Pct"],
               "regression_at_least_3_percent": must_review(summary)}
    audit_dir, decision = run_recovery_audit(args, state, details)
    details.update(audit_dir=str(audit_dir), greedy_diagnosis=decision)
    branch = training_route(details)
    if branch not in TRAINING_BRANCHES:
        set_status(directory, branch, **details)
    elif (directory / REVIEW_MARKER).is_file():
        set_status(directory, "awaiting_codex_review", **details, recommended_training=branch)
        return False
    else:
        start_next_training(args, branch, details)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pid", type=int)
    parser.add_argument("--source-started", type=int)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-name")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--enable-codex-review", action="store_true")
    modes.add_argument("--approve-branch", choices=TRAINING_BRANCHES)
    modes.add_argument("--retry-process-check", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.enable_codex_review:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with run_lock(args.run_dir / "handoff.lock") as acquired:
            if not acquired:
                parser.error("Windows handoff has already started; cannot change its review mode while it is running")
            state_path = args.run_dir / "status.json"
            if state_path.exists() and json.loads(state_path.read_text(encoding="utf-8"))["stage"] != "waiting_for_8to12":
                parser.error("Windows handoff has progressed beyond the waiting stage")
            (args.run_dir / REVIEW_MARKER).touch()
        print("Windows handoff will wait for Codex review before launching either training branch.")
        return
    if args.approve_branch:
        approve_branch(args.run_dir, args.approve_branch)
        print(f"Approved {args.approve_branch}; Windows will launch it at the next poll.")
        return
    if args.retry_process_check:
        if args.source_started is None:
            parser.error("Retry requires --source-started")
        retry_process_check(args.run_dir, args.source_started)
        print("Update-300 artifacts verified; the handoff is ready to evaluate both checkpoints.")
        return
    if args.source_pid is None or args.source_started is None:
        parser.error("Windows polling requires --source-pid and --source-started")
    if args.check_only:
        old = index_results(OLD / "comparison.csv", "state44")
        print(f"Source alive: {process_matches(args.source_pid, args.source_started)}")
        print(f"Source completed: {source_finished(args.source_started)}")
        print(f"Reference cases: {len(old)}, mean OBJ: {mean(row['OBJ'] for row in old.values()):.6f}")
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(args.run_dir / "handoff.lock") as acquired:
        if not acquired:
            return
        try:
            finished = handoff(args)
        except Exception:
            set_status(args.run_dir, "failed", error=traceback.format_exc())
            finished = True
        if finished and args.task_name:
            with (args.run_dir / "handoff.log").open("ab") as log:
                subprocess.run(["schtasks.exe", "/Change", "/TN", args.task_name, "/Disable"],
                               stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)


if __name__ == "__main__":
    main()
