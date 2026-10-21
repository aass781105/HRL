"""One changed event, bounded to the following arrival; no full episode runs."""

import copy
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from analysis import run_mix_state33_comparison as evaluation
from analysis.analyze_state33_hold import observations
from analysis.run_state32_counterfactual import digest, finishes, job_snapshot, normalized
from analysis.run_baseline_sensitivity import apply_test_relocation, check_close, read_csv, unique_file, write_csv
from analysis.run_mch2_r3_comparison import configure
from stability_metrics import compute_dynamic_stability_counts, compute_release_stability_cost

OUTPUT = ROOT / "analysis_results/op1_one_hold_u5e2_20261019"
SCENARIO, SEED, TARGET, STOP = "urgent", 5, 2, 3


class LocalDone(Exception):
    pass


def run_local(hrl, configs, base, values, source, expected_obs, expected_steps, action):
    configure(configs, base, values, SCENARIO, "local", SEED, OUTPUT)
    apply_test_relocation(configs, 50, 50)
    configs.device = "cpu"
    jobs = {int(r["job_id"]): r for r in read_csv(unique_file(source["Output_Dir"], "_env_jobs.csv"))}
    original_world = hrl.create_dynamic_world
    original_state = hrl.calculate_hl_gate_state
    original_mask = hrl.mask_hl_action_logits
    original_release = hrl.release_with_lower_method
    original_tick = hrl.GlobalTimelineOrchestrator.tick_without_release
    captured, rows = {"event": 0, "interventions": 0}, []

    def world(*args, **kwargs):
        result = original_world(*args, **kwargs)
        captured["orch"] = result[2]
        return result

    def state(*args, **kwargs):
        result = original_state(*args, **kwargs)
        captured.update(obs=result.copy(), time=float(args[2]))
        return result

    def mask(logits, available):
        result = original_mask(logits, available)
        captured["event"] += 1
        event, orch = captured["event"], captured["orch"]
        assert event <= STOP
        if event <= TARGET or action == "Greedy":
            np.testing.assert_allclose(captured["obs"], expected_obs[event - 1].numpy(), atol=1e-5, rtol=1e-6)
            assert int(result.argmax(-1)) == int(expected_steps[event - 1]["Action_Requested"])
        all_jobs = list(orch._last_jobs_snapshot) + list(orch.buffer)
        for job in all_jobs:
            reference = jobs[int(job.job_id)]
            check_close(job.meta["due_date"], reference["due_date"], "Same due date")
            check_close(job.meta["t_arrive"], reference["arrive_time"], "Same arrival time")
            for i, op in enumerate(job.operations):
                np.testing.assert_allclose(op.time_row, [float(v) for v in reference[f"op{i}_pt_row"].split("|")])
        captured["before"] = copy.deepcopy(orch._last_full_rows)
        due = {jid: float(j["due_date"]) for jid, j in jobs.items() if float(j["arrive_time"]) <= captured["time"]}
        captured["due"] = due
        if "prev_td" not in captured:
            captured["prev_td"] = orch.get_total_tardiness_estimate(due)
            captured["prev_mk"] = orch.current_plan_makespan(captured["time"])
        captured["before_td"] = orch.get_total_tardiness_estimate(due)
        captured["policy_action"] = int(result.argmax(-1))
        captured["probabilities"] = result.softmax(-1)[0].tolist()
        if event == TARGET:
            snapshot = {
                "time": captured["time"], "observation": captured["obs"],
                "rows": orch._last_full_rows, "global_rows": orch._global_rows,
                "jobs": [job_snapshot(j) for j in orch._last_jobs_snapshot],
                "buffer": [job_snapshot(j) for j in orch.buffer],
                "mft": orch.machine_free_time, "orch_time": orch.t,
                "history": orch._job_history_finishes,
                "generator": orch.generator.rng.bit_generator.state,
                "generator_next_id": orch.generator._next_id,
                "numpy_rng": np.random.get_state(), "random_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
            }
            captured["boundary"] = normalized(snapshot)
            captured["boundary_hash"] = digest(snapshot)
            assert len(orch.buffer) == 1
            captured["candidate"] = int(orch.buffer[0].job_id)
            assert captured["policy_action"] == 2
            if action == "HOLD":
                captured["interventions"] += 1
                result = torch.full_like(result, -1e9)
                result[:, 0] = 0
        return result

    def after(orch, released_ids):
        event, now = captured["event"], captured["time"]
        td = float(orch.get_total_tardiness_estimate(captured["due"]))
        mk = float(orch.current_plan_makespan(now))
        metrics = compute_dynamic_stability_counts(captured["before"], orch._last_full_rows, now)
        sc = compute_release_stability_cost(metrics)
        released = bool(released_ids)
        rtd = -float(values["hl_td_reward_coef"]) * (td - captured["prev_td"]) / 50 if released else 0
        rmk = -float(values["hl_mk_reward_coef"]) * (mk - captured["prev_mk"]) / 50 if released else 0
        rst = -float(values["hl_stability_reward_coef"]) * sc
        finish = finishes(orch)
        candidate = captured.get("candidate")
        candidate_finish = finish.get(candidate)
        row = {
            "Branch": action, "Event": event, "Time": now,
            "Policy_Action": captured["policy_action"],
            "Executed_Action": 0 if event == TARGET and action == "HOLD" else captured["policy_action"],
            "OP1_Slack": float(captured["obs"][32]) * 50,
            "P_HOLD": captured["probabilities"][0], "P_PPO": captured["probabilities"][1],
            "P_Greedy": captured["probabilities"][2],
            "Released_IDs": json.dumps(released_ids), "Buffer_IDs": json.dumps([int(j.job_id) for j in orch.buffer]),
            "TD_Before": captured["before_td"], "TD_After": td, "MK": mk,
            "ASD": metrics["abs_start_time_deviation"], "Flip": metrics["pair_flip_count"],
            "MCh": metrics["machine_change_count"], "SC": sc,
            "RTD": rtd, "RMK": rmk, "RStab": rst, "R": rtd + rmk + rst,
            "Candidate_ID": candidate if candidate is not None else "",
            "Candidate_Due": float(jobs[candidate]["due_date"]) if candidate is not None else "",
            "Candidate_Finish": candidate_finish if candidate_finish is not None else "",
            "Candidate_Planned_TD": max(0., candidate_finish - float(jobs[candidate]["due_date"]))
                if candidate_finish is not None else "",
        }
        if action == "Greedy" or event < TARGET:
            expected = expected_steps[event - 1]
            for local, native in (("MK", "Makespan"), ("TD_After", "TD_After"), ("ASD", "ASD"),
                                  ("Flip", "Flip"), ("MCh", "Machine_Change"), ("SC", "Stability_Cost"),
                                  ("RTD", "Reward_TD"), ("RMK", "Reward_MK"), ("RStab", "Reward_Stab")):
                check_close(row[local], expected[native], "Native replay " + local)
        rows.append(row)
        if released:
            captured["prev_td"], captured["prev_mk"] = td, mk
        if event == STOP:
            captured["end_rows"] = copy.deepcopy(orch._last_full_rows)
            raise LocalDone

    def release(orch, t, *args, **kwargs):
        result = original_release(orch, t, *args, **kwargs)
        after(orch, result["released_job_ids"])
        return result

    def tick(orch, t):
        result = original_tick(orch, t)
        after(orch, [])
        return result

    with (OUTPUT / f"{action}.log").open("w", encoding="utf-8") as log, redirect_stdout(log), \
         patch.object(hrl, "create_dynamic_world", world), \
         patch.object(hrl, "calculate_hl_gate_state", state), \
         patch.object(hrl, "mask_hl_action_logits", mask), \
         patch.object(hrl, "release_with_lower_method", release), \
         patch.object(hrl.GlobalTimelineOrchestrator, "tick_without_release", tick):
        try:
            # Preserve the original 160-event terminal flag, but stop after e3.
            hrl.run_event_driven_until_nevents(max_events=160,
                interarrival_mean=float(configs.interarrival_mean), burst_K=int(configs.burst_size),
                write_outputs=False, seed_override=SEED, sample_seed_override=SEED)
        except LocalDone:
            pass
    assert captured["event"] == STOP and len(rows) == STOP
    assert captured["interventions"] == int(action == "HOLD")
    (OUTPUT / f"{action}_boundary.json").write_text(json.dumps({
        "Before": captured["boundary"], "Before_SHA256": captured["boundary_hash"],
        "End_Rows": captured["end_rows"], "Rows": rows,
    }, indent=2), encoding="utf-8")
    return rows, captured["boundary_hash"]


def main():
    values, _, _, inputs, _ = evaluation.preflight()
    source = next(r for r in read_csv(evaluation.OUTPUT / "new_model_results.csv")
                  if r["Scenario"] == SCENARIO and int(r["Seed"]) == SEED)
    expected_obs, _ = observations(source["Output_Dir"], 33)
    expected_steps, _, _, _ = evaluation.inspect_run(source["Output_Dir"], 160, "state33")
    row = expected_steps[TARGET - 1]
    assert row["Action_Requested"] == "2" and float(row["Candidate_OP1_Slack"]) > 500
    assert float(row["Reward_TD"]) == float(row["Reward_MK"]) == float(row["TD_After"]) == 0
    assert float(row["Reward_Stab"]) < 0
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / "manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(), "scenario": SCENARIO,
        "seed": SEED, "changed_event": TARGET, "stop_after_event": STOP,
        "protocol": "Native HRL_MAIN; one Greedy-to-HOLD intervention; native policy at next arrival; no full episodes or plots",
        "source": source, "config": values, "protected_inputs_sha256": inputs,
    }, indent=2), encoding="utf-8")
    evaluation.init_worker()
    all_rows, hashes = [], []
    for action in ("Greedy", "HOLD"):
        rows, boundary = run_local(evaluation._hrl, evaluation._configs, evaluation._base,
                                   values, source, expected_obs, expected_steps, action)
        all_rows.extend(rows)
        hashes.append(boundary)
        write_csv(OUTPUT / "local_event_comparison.csv", all_rows)
        print(f"[DONE] {action}, stopped immediately after event {STOP}", flush=True)
    assert hashes[0] == hashes[1], "Branches must share exact preaction state and RNG"
    assert all(evaluation.sha256(Path(path)) == value for path, value in inputs.items())
    print(json.dumps(all_rows, indent=2))
    print(f"[COMPLETE] One target event; two bounded prefixes only: {OUTPUT}")


if __name__ == "__main__":
    main()
