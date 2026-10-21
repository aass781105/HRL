"""Compare real rollout and validation workers without training any model."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attach_trace(env):
    """Observe all arrivals, including automatic HOLDs inside reset/step."""
    import numpy as np
    import train_hl_ppo_gate as training

    trace = []
    original = env._single_arrival_step

    def plan_digest():
        rows = env.orch._global_rows + env.orch._last_full_rows
        return digest(sorted(
            (int(row["job"]), int(row["op"]), int(row["machine"]),
             float(row["start"]), float(row["end"])) for row in rows))

    def traced_step(action):
        state = np.asarray(env._observe(), dtype=float).tolist()
        row = {
            "Event": int(env.events_done + 1), "Time": float(env.t_now),
            "Requested_Action": int(action), "State": state,
            "Action_Mask": np.asarray(env.get_action_mask(), dtype=bool).tolist(),
            "Buffer_IDs": [int(job.job_id) for job in env.orch.buffer],
            "Known_Due_Dates_Hash": digest(sorted(
                (int(job), float(due)) for job, due in env.all_job_due_dates.items())),
            "Plan_Before_Hash": plan_digest(),
            "TD_Before": float(env.orch.get_total_tardiness_estimate(env.all_job_due_dates)),
        }
        reward, info, done = original(action)
        row.update(
            Executed_Action=int(info.get("executed_action", action)), Reward=float(reward),
            TD_After=float(info["actual_td"]), MK_After=float(info["current_mk"]),
            ASD=float(env.release_abs_start_time_deviation),
            Flip=int(env.release_pair_flip_count), MCh=int(env.release_machine_change_count),
            SC=float(env.release_stability_cost_total), Done=bool(done),
            Plan_After_Hash=plan_digest(), Buffer_After=len(env.orch.buffer),
        )
        trace.append(row)
        if len(trace) % 40 == 0 or done:
            print(f"[AUDIT] {env._audit_role} arrivals={len(trace)} TD={row['TD_After']:.2f}", flush=True)
        return reward, info, done

    env._single_arrival_step = traced_step
    env.get_audit_trace = lambda: trace

    def summary(seed, counts, info):
        return training.validation_case_metrics(env, seed, counts, info)

    env.get_audit_summary = summary
    return env


class WorkerFactory:
    def __init__(self, config_path, device, role, interval):
        self.config_path, self.device = str(config_path), device
        self.role, self.interval = role, int(interval)

    def __call__(self):
        # Spawn imports params independently, so pass the same YAML explicitly.
        sys.argv = [sys.argv[0], "--config", self.config_path, "--device", self.device]
        import matplotlib
        matplotlib.use("Agg")
        import torch
        import train_hl_ppo_gate as training

        torch.set_num_threads(1)
        training.configs.hl_gate_decision_interval = self.interval
        original_build = training.build_env

        def traced_build(*args, **kwargs):
            if self.role == "validation" and kwargs.get("scenario_override"):
                # Match cadence for this audit only; production validation remains interval one.
                kwargs["decision_interval_override"] = self.interval
            env = original_build(*args, **kwargs)
            env._audit_role = self.role
            return attach_trace(env)

        training.build_env = traced_build
        worker = training.make_env(0)()

        def active_trace():
            # Gym's default forwarding finds the retained training env, not validation.
            active = worker._validation_env if worker._validation_env is not None else worker.env
            return active.get_audit_trace()

        worker.get_audit_trace = active_trace
        return worker


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def compare_traces(left, right, tolerance=1e-6):
    import numpy as np

    differences = []
    max_state_error = 0.
    for a, b in zip(left, right):
        for key in a:
            av, bv = a[key], b[key]
            if key == "State":
                error = float(np.max(np.abs(np.asarray(av) - np.asarray(bv))))
                max_state_error = max(max_state_error, error)
                equal = np.allclose(av, bv, rtol=0, atol=tolerance)
            elif isinstance(av, float):
                equal = bool(np.isclose(av, bv, rtol=0, atol=tolerance))
            else:
                equal = av == bv
            if not equal:
                differences.append({"Event": a["Event"], "Field": key, "Training": av, "Validation": bv})
    if len(left) != len(right):
        differences.append({"Field": "Trace_Length", "Training": len(left), "Validation": len(right)})
    return differences, max_state_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.config, args.weights = args.config.resolve(), args.weights.resolve()
    out = args.output_dir or ROOT / "analysis_results" / (
        "worker_equivalence_ep20_baseline999_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    protected = [args.config, args.weights]
    before = {str(path): file_digest(path) for path in protected}

    from analysis.evaluate_hlppo_fixed_training_instance import import_project, make_model
    api = import_project(args.config)
    import gymnasium as gym
    import numpy as np
    import torch
    import train_hl_ppo_gate as training

    torch.set_num_threads(1)
    api["configs"].device = args.device
    device = torch.device(args.device)
    model = make_model(api, args.weights, device)
    names = tuple(training.configured_action_names())
    pools = []
    decisions = {role: [] for role in ("training", "validation")}
    start = time.perf_counter()
    try:
        for role in decisions:
            pools.append(gym.vector.AsyncVectorEnv(
                [WorkerFactory(args.config, args.device, role, args.interval)],
                context="spawn", autoreset_mode=gym.vector.AutoresetMode.DISABLED))
        train_pool, val_pool = pools
        train_state, train_info = train_pool.reset(seed=args.seed)
        val_pool.reset(seed=42)
        output = val_pool.call("begin_validation", [("baseline", args.seed)],
                               training.validation_config_overrides())[0]
        states = [train_state[0], output[0]]
        masks = [training.vector_action_masks_from_info(train_info, 1, len(names))[0],
                 np.asarray(output[1]["action_mask"], dtype=bool)]
        counts = [np.zeros(len(names), dtype=int), np.zeros(len(names), dtype=int)]
        final_info = [None, None]
        finished = [False, False]
        while not all(finished):
            for idx, (role, pool) in enumerate(zip(decisions, pools)):
                if finished[idx]:
                    continue
                with torch.inference_mode():
                    logits, _ = model(torch.as_tensor(states[idx], dtype=torch.float32, device=device).unsqueeze(0))
                    logits = training.mask_hl_action_logits(logits, masks[idx])
                    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                    selected = int(probs.argmax())
                decisions[role].append({"Decision": len(decisions[role]) + 1,
                                        "Action": selected, "Probabilities": probs.tolist(),
                                        "State": np.asarray(states[idx], dtype=float).tolist()})
                counts[idx][selected] += 1
                pool.step_async(np.asarray([selected]))
            for idx, pool in enumerate(pools):
                if finished[idx]:
                    continue
                obs, _, terminated, truncated, infos = pool.step_wait()
                states[idx] = obs[0]
                masks[idx] = training.vector_action_masks_from_info(infos, 1, len(names))[0]
                finished[idx] = bool(terminated[0] or truncated[0])
                if finished[idx]:
                    final_info[idx] = {"release_count": training.get_info_value(infos, "release_count", 0, 0)}

        traces = [pool.call("get_audit_trace")[0] for pool in pools]
        summaries = [train_pool.call("get_audit_summary", args.seed, counts[0], final_info[0])[0],
                     val_pool.call("get_validation_result")[0]]
        for role, trace, summary in zip(decisions, traces, summaries):
            summary.update(Path=role, Decisions=len(decisions[role]), Arrivals=len(trace))
            if len(trace) != int(api["configs"].event_horizon) or not trace[-1]["Done"]:
                raise RuntimeError(f"Incomplete {role} rollout")
            write_csv(out / f"{role}_events.csv", trace)
            write_csv(out / f"{role}_decisions.csv", decisions[role])
        differences, error = compare_traces(*traces)
        decision_differences, decision_error = compare_traces(
            [{"Event": r["Decision"], **r} for r in decisions["training"]],
            [{"Event": r["Decision"], **r} for r in decisions["validation"]])
        write_csv(out / "summary.csv", summaries)
        after = {str(path): file_digest(path) for path in protected}
        result = {
            "weights": str(args.weights), "scenario": "baseline", "seed": args.seed,
            "interval": args.interval, "selection": "argmax", "device": args.device,
            "greedy_search": "0/0", "tolerance": 1e-6,
            "event_difference_count": len(differences), "first_event_difference": next(iter(differences), None),
            "decision_difference_count": len(decision_differences),
            "first_decision_difference": next(iter(decision_differences), None),
            "max_event_state_error": error, "max_decision_state_error": decision_error,
            "worker_pids": [pool.processes[0].pid for pool in pools],
            "protected_files_unchanged": before == after, "protected_sha256": before,
            "elapsed_seconds": time.perf_counter() - start, "summaries": summaries,
            "audit_scope": "Matched-cadence environment/worker paths; no optimizer or rollout sampling.",
        }
        (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if differences or decision_differences:
            (out / "differences.json").write_text(
                json.dumps({"events": differences, "decisions": decision_differences}, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        print(f"[AUDIT] Output: {out}", flush=True)
        if before != after:
            raise RuntimeError("Protected inputs changed during the audit")
    finally:
        for pool in pools:
            pool.close()


if __name__ == "__main__":
    main()
