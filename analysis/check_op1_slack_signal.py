"""Check a first-operation insertion signal on saved paired interventions."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import greedy_insertion as greedy

SOURCE = ROOT / "analysis_results/s32_cf2_20261019"
OUTPUT = ROOT / "analysis_results/s32_op1_slack_20261019"


class SnapshotOperation:
    def __init__(self, data):
        self.data = data

    def proc_time_on(self, machine):
        row = self.data.get("time_row")
        if row is not None:
            return row[machine]
        times = self.data.get("machine_times") or {}
        return times.get(str(machine), times.get(machine, 0.0))


def restore_job(data):
    return SimpleNamespace(
        job_id=int(data["id"]), meta=copy.deepcopy(data["meta"]),
        operations=[SnapshotOperation(op) for op in data["ops"]],
    )


def work_estimate(job):
    value = float(job["meta"].get("total_proc_time", 0) or 0)
    if value <= 0:
        value = sum(float(op.get("avg_proc_time", 0) or 0) for op in job["ops"])
    return max(0.0, value)


def op1_probe(old_rows, old_jobs, new_job, now, machines):
    """Stop before OP2 while retaining the real scorer's pending-OP estimate."""
    captured = {}
    original = greedy._prepare_incremental_evaluator

    class FirstInserted(Exception):
        pass

    def intercept(*args, **kwargs):
        key, current = args[6], args[7]
        if key[0] == new_job.job_id and captured.get("first_key") is not None:
            captured["start"] = current["start"][captured["first_key"]]
            captured["machine"] = current["machine"][captured["first_key"]]
            raise FirstInserted
        captured["first_key"] = key
        return original(*args, **kwargs)

    with patch.object(greedy, "_prepare_incremental_evaluator", intercept):
        try:
            rows = greedy.greedy_insert(old_rows, old_jobs, [new_job], now, machines,
                                        variant="baseline")
        except FirstInserted:
            return captured["start"], captured["machine"]
    first = min((r for r in rows if r["job"] == new_job.job_id), key=lambda r: r["op"])
    return first["start"], first["machine"]


def main():
    inputs = [SOURCE / "all_branch_results.csv", *sorted((SOURCE / "boundaries").glob("*_Greedy.json"))]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    with inputs[0].open(encoding="utf-8-sig", newline="") as stream:
        branches = list(csv.DictReader(stream))
    results = []
    for path in inputs[1:]:
        case = path.stem.removesuffix("_Greedy")
        boundary = json.loads(path.read_text(encoding="utf-8"))
        state = boundary["Before"]["Snapshot"]
        now = float(boundary["Before"]["Time"])
        released = boundary["After"]["Released_IDs"]
        assert len(released) == 1
        candidate = next(j for j in state["buffer"] if j["id"] == released[0])
        due = float(candidate["meta"]["due_date"])
        work = work_estimate(candidate)
        old_jobs = [restore_job(j) for j in state["scheduled_jobs"]]
        old_ids = {j.job_id for j in old_jobs}
        old_rows = [r for r in state["last_rows"] if int(r["job"]) in old_ids]
        job = restore_job(candidate)
        machines = len(state["mft"])
        first_start, first_machine = op1_probe(old_rows, old_jobs, job, now, machines)
        initial = greedy.greedy_insert(old_rows, old_jobs, [job], now, machines, variant="baseline")
        initial_ops = sorted((r for r in initial if r["job"] == job.job_id), key=lambda r: r["op"])
        assert abs(first_start - initial_ops[0]["start"]) < 1e-7
        assert first_machine == initial_ops[0]["machine"]
        replay = greedy.greedy_insert(
            old_rows, old_jobs, [job], now, machines, variant="greedy_relocation",
            relocation_candidates=50, relocation_passes=50, relocation_seed=0,
            relocation_continue_on_stagnation=True,
        )
        replay_map = {(r["job"], r["op"]): r for r in replay}
        expected = [r for r in boundary["After"]["Rows"] if int(r["job"]) in old_ids | {job.job_id}]
        assert len(replay_map) == len(expected)
        for row in expected:
            actual = replay_map[(row["job"], row["op"])]
            for name in ("machine", "start", "end"):
                assert abs(float(actual[name]) - float(row[name])) < 1e-7, (case, name)
        final_ops = sorted((r for r in replay if r["job"] == job.job_id), key=lambda r: r["op"])
        paired = {r["Action"]: r for r in branches if r["Case"] == case}
        obj_delta = float(paired["PPO"]["OBJ"]) - float(paired["Greedy"]["OBJ"])
        slack = due - first_start - work
        ordinary = due - now - work
        assert abs(ordinary - float(state["observation"][2]) * 50) < 1e-3
        assert first_start >= now - 1e-7
        results.append({
            "Case": case, "Scenario": paired["Greedy"]["Scenario"],
            "Seed": int(paired["Greedy"]["Seed"]), "Event": int(paired["Greedy"]["Event"]),
            "Candidate_ID": job.job_id, "Now": now, "Due": due, "Estimated_Work": work,
            "Ordinary_Slack": ordinary, "OP1_Start_After_OP1_Only": first_start,
            "OP1_Machine_After_OP1_Only": first_machine, "OP1_Wait": first_start - now,
            "OP1_Start_Slack": slack,
            "OP1_Start_After_Initial_Full_Insert": initial_ops[0]["start"],
            "OP1_Start_After_Relocation50x50": final_ops[0]["start"],
            "OP1_Start_Slack_After_Relocation50x50": due - final_ops[0]["start"] - work,
            "Candidate_Finish_After_Initial_Full_Insert": initial_ops[-1]["end"],
            "Full_Insert_Slack_No_Relocation": due - initial_ops[-1]["end"],
            "Candidate_Finish_After_Relocation50x50": final_ops[-1]["end"],
            "Full_Insert_Slack_Relocation50x50": due - final_ops[-1]["end"],
            "Candidate_TD_After_Initial_Full_Insert": max(0., initial_ops[-1]["end"] - due),
            "Candidate_TD_After_Relocation50x50": max(0., final_ops[-1]["end"] - due),
            "Greedy_Final_OBJ": float(paired["Greedy"]["OBJ"]),
            "PPO_Final_OBJ": float(paired["PPO"]["OBJ"]),
            "PPO_Minus_Greedy_Final_OBJ": obj_delta,
            "Preferred_Of_PPO_Greedy": "PPO" if obj_delta < 0 else "Greedy",
            "Negative_OP1_Slack": int(slack < 0),
        })
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value for name, value in hashes.items())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "event_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = {
        "Formula": "due - OP1_start_after_first_insertion - ordinary_estimated_total_work",
        "Method": "Replay only static insertion on saved states; abort before OP2; retain all pending OPs in scorer.",
        "Validated": "Full initial insertion agrees with OP1 probe; relocation50x50 reproduces all saved operation assignments/times.",
        "Label": "Sign of PPO minus Greedy final closed-loop OBJ at the same intervention state; not universal feasibility.",
        "Selected_Cases": len(results),
        "Matched_Negative_Slack_To_PPO_Better": sum(bool(r["Negative_OP1_Slack"]) == (r["Preferred_Of_PPO_Greedy"] == "PPO") for r in results),
        "Matched_Negative_Full_Insert_Slack_No_Relocation": sum((r["Full_Insert_Slack_No_Relocation"] < 0) == (r["Preferred_Of_PPO_Greedy"] == "PPO") for r in results),
        "Matched_Negative_Full_Insert_Slack_Relocation50x50": sum((r["Full_Insert_Slack_Relocation50x50"] < 0) == (r["Preferred_Of_PPO_Greedy"] == "PPO") for r in results),
        "Limitations": ["Six previously selected cases; not an unbiased validation sample.",
                        "Positive OP1 slack ignores downstream machine waits and cannot guarantee on-time completion.",
                        "Only PPO versus Greedy is labeled; HOLD may yield a better final OBJ.",
                        "No dynamic simulation, policy, state, YAML, or checkpoint was changed."],
        "Input_SHA256": hashes,
    }
    (OUTPUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print("{} ordinary={:.2f} OP1_slack={:.2f} full_slack={:.2f} relocation_full_slack={:.2f} PPO-G_OBJ={:+.2f} prefer={}".format(
            r["Case"], r["Ordinary_Slack"], r["OP1_Start_Slack"],
            r["Full_Insert_Slack_No_Relocation"], r["Full_Insert_Slack_Relocation50x50"],
            r["PPO_Minus_Greedy_Final_OBJ"], r["Preferred_Of_PPO_Greedy"]))
    print(json.dumps({k: v for k, v in report.items() if k != "Input_SHA256"}, indent=2))


if __name__ == "__main__":
    main()
