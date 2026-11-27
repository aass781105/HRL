"""Compare a fixed mix3 checkpoint or evaluate PPO release rules on validation cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import sys

from evaluate_hl_due_date import capture_event_trace
from evaluate_hlppo_fixed_training_instance import PROJECT_ROOT, import_project, make_env, make_model, write_csv


SCENARIOS = ("baseline", "urgent", "burst_cluster")
METHODS = ("hrl", "conditional", "periodic10")
CONDITIONAL_ADVANCE70 = "conditional_advance70"
PERIODIC_ARRIVAL_CADENCES = {f"periodic{cadence}": cadence for cadence in (5, 10, 15, 20)}
_WORKER = None


def run_case(api, model, device, scenario, seed, method, *, action_override=None, greedy_diagnostics=False):
    from hl_gate_env import get_hl_action_names
    from hrl_main import should_release_slack_threshold

    env = make_env(api, decision_interval=1)
    env.scenario_override = scenario
    names = get_hl_action_names(api["configs"])
    hold, ppo = names.index("HOLD"), names.index("PPO")
    objective = api["compute_composite_objective"]
    trace = capture_event_trace(env, names, objective, greedy_diagnostics=greedy_diagnostics)
    counts = dict.fromkeys(names, 0)
    torch = api["torch"]
    cadence = PERIODIC_ARRIVAL_CADENCES.get(method)
    try:
        obs, info = env.reset(seed=seed)
        initial_releases = env.release_count
        with torch.inference_mode():
            while True:
                action = hold
                if method == "hrl":
                    logits, _ = model(torch.as_tensor(obs, device=device).unsqueeze(0))
                    action = int(api["mask_hl_action_logits"](logits, info["action_mask"]).argmax().item())
                elif method == CONDITIONAL_ADVANCE70 and info["action_mask"][ppo] and any(
                    change["direction"] == "advance" and isclose(change["fraction"], 0.70)
                    for change in env._pending_due_changes
                ):
                    action = ppo
                elif env._pending_arrival:
                    if cadence is not None:
                        release = (env.events_done + 1) % cadence == 0
                    else:
                        t_now = float(env.t_now)
                        release = should_release_slack_threshold(
                            len(env.orch.buffer), env._get_buffer_stats(t_now)["min_slack"], 0.0,
                            t_now, env.orch._last_full_rows, env.orch.M,
                        )
                    action = ppo if release else hold
                if action_override is not None:
                    action = action_override(env, info, names, action)
                obs, _, done, truncated, info = env.step(action)
                counts[names[info["executed_action"]]] += 1
                if truncated:
                    raise RuntimeError(f"Truncated case: {scenario}/{method}")
                if done:
                    break

        arrivals = tuple(row["Time"] for row in trace if row["Is_Arrival"])
        audits = list(env.due_date_event_log)
        timeline = tuple((r["time"], r["direction"], r["fraction"]) for r in audits)
        if len(arrivals) != env.event_horizon or len(timeline) != info["due_date_events_planned"]:
            raise RuntimeError(f"Incomplete replay: {scenario}/{method}")
        if not all(row["Actor_Decision"] for row in trace):
            raise RuntimeError("Evaluation must allow decisions at every actionable event")
        stats = env.orch.get_final_kpi_stats(env.all_job_due_dates)
        raw_sc = (env.release_abs_start_time_deviation, env.release_pair_flip_count,
                  env.release_machine_change_count)
        summary = dict(
            Scenario=scenario, Seed=seed, Method=method, Decision_Interval=1,
            MK=stats["makespan"], TD=stats["tardiness"], SC=env.release_stability_cost_total,
            OBJ=objective(stats["makespan"], stats["tardiness"], *raw_sc),
            ASD=raw_sc[0], Flip=raw_sc[1], Machine_Change=raw_sc[2],
            Release_Count=env.release_count - initial_releases,
            Arrivals=len(arrivals), Due_Planned=len(timeline), Due_Applied=info["due_date_events_applied"],
            **{f"{name}_Count": count for name, count in counts.items()},
            **{f"Due_{name}_Count": sum(r["applied"] and r["action"] == name for r in audits)
               for name in names},
        )
        return summary, trace, audits, (arrivals, timeline)
    finally:
        env.close()


def initialize_worker(config, device_name, weights, use_validation_overrides):
    global _WORKER
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(config), "--device", device_name]
    import params

    api = import_project(config)
    torch = api["torch"]
    torch.set_num_threads(1)
    cfg = params.configs
    device = torch.device(cfg.device)
    if use_validation_overrides:
        from train_hl_ppo_gate import validation_config_overrides

        vars(cfg).update(validation_config_overrides())
    model = make_model(api, weights, device) if weights is not None else None
    _WORKER = api, model, device


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_reference_schedule(directory, scenario, seed, method):
    stem = f"{scenario}_seed{seed}_{method}"
    trace = read_csv(directory / f"{stem}_trace.csv")
    audits = read_csv(directory / f"{stem}_due_events.csv")
    arrivals = tuple(float(row["Time"]) for row in trace if row["Is_Arrival"] == "True")
    timeline = tuple((float(row["time"]), row["direction"], float(row["fraction"])) for row in audits)
    return arrivals, timeline


def read_reference_cases(directory, cases, model_label):
    requested = {(scenario, seed, method) for scenario, seed in cases for method in METHODS}
    results = {}
    for raw in read_csv(directory / "comparison.csv"):
        scenario, seed, method = raw["Scenario"], int(raw["Seed"]), raw["Method"]
        key = scenario, seed, method
        if key not in requested:
            continue
        if key in results or int(raw["Decision_Interval"]) != 1:
            raise ValueError(f"Duplicate case or invalid interval in reference results: {key}")
        results[key] = dict(
            Scenario=scenario, Seed=seed, Method=model_label if method == "hrl" else method,
            **{name: float(value) for name, value in raw.items() if name not in ("Scenario", "Seed", "Method")},
        )
    if results.keys() != requested:
        raise ValueError("Reference results do not cover every requested case and method")
    return results


def read_extension_rows(directory, methods, new_cases):
    old = {}
    new_cases = set(new_cases)
    for row in read_csv(directory / "comparison.csv"):
        method = row["Method"]
        if method not in methods:
            continue
        scenario, seed = row["Scenario"], int(row["Seed"])
        key = (scenario, seed, method)
        if scenario not in SCENARIOS or key in old or (scenario, seed) in new_cases:
            raise ValueError(f"Duplicate, overlapping, or unexpected case in extension: {key}")
        values = {
            name: float(value) for name, value in row.items() if name not in ("Scenario", "Seed", "Method")
        }
        old[key] = dict(Scenario=scenario, Seed=seed, Method=method, **values)
    seeds = {seed for _, seed, _ in old}
    if not seeds or old.keys() != {
        (scenario, seed, method) for scenario in SCENARIOS for seed in seeds for method in methods
    }:
        raise ValueError("Extension requires a complete paired set of prior seeds")
    return list(old.values())


def run_instance(scenario, seed, methods, output_dir, include_seed, reference_dir=None, greedy_diagnostics=False):
    rows = []
    reference = (
        read_reference_schedule(reference_dir, scenario, seed, "hrl") if reference_dir is not None else None
    )
    if reference_dir is not None:
        for method in METHODS[1:]:
            if read_reference_schedule(reference_dir, scenario, seed, method) != reference:
                raise RuntimeError(f"Stored schedules differ: {scenario}/{seed}/{method}")
    for method in methods:
        summary, trace, audits, schedule = run_case(
            *_WORKER, scenario, seed, method, greedy_diagnostics=greedy_diagnostics,
        )
        if reference is not None and schedule != reference:
            raise RuntimeError(f"Arrival or due-change event inputs differed: {scenario}/{seed}/{method}")
        reference = schedule
        rows.append(summary)
        stem = f"{scenario}_seed{seed}_{method}" if include_seed else f"{scenario}_{method}"
        write_csv(output_dir / f"{stem}_trace.csv", trace)
        write_csv(output_dir / f"{stem}_due_events.csv", audits)
        print(f"{scenario} seed={seed} {method}: MK={summary['MK']:.2f} TD={summary['TD']:.2f} "
              f"SC={summary['SC']:.2f} OBJ={summary['OBJ']:.2f}", flush=True)
    return rows


def write_test_summary(output_dir, rows):
    summaries = []
    for scenario in (*SCENARIOS, "overall"):
        for method in dict.fromkeys(r["Method"] for r in rows):
            group = [r for r in rows if r["Method"] == method and
                     (scenario == "overall" or r["Scenario"] == scenario)]
            summary = dict(Scenario=scenario, Method=method, N=len(group))
            for metric in ("MK", "TD", "SC", "OBJ", "HOLD_Count", "PPO_Count", "Greedy_Count",
                           "Due_Applied", "Due_HOLD_Count", "Due_PPO_Count", "Due_Greedy_Count"):
                if metric in group[0]:
                    values = [r[metric] for r in group]
                    summary[f"{metric}_Mean"] = mean(values)
                    summary[f"{metric}_SD"] = stdev(values) if len(values) > 1 else None
            summaries.append(summary)
    write_csv(output_dir / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Defaults to hl_ppo_model_path in the YAML")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validation-rules", action="store_true",
                       help="Run only conditional and periodic10 on the YAML validation cases")
    modes.add_argument("--test-seeds", type=int, nargs="+",
                       help="Compare all three methods on each scenario and specified seed")
    parser.add_argument("--reuse-test-dir", type=Path,
                        help="Verify and reuse a previous test batch, running only the new HRL checkpoint")
    parser.add_argument("--methods", nargs="+",
                        choices=("hrl", "conditional", CONDITIONAL_ADVANCE70, *PERIODIC_ARRIVAL_CADENCES),
                        help="Select the methods to run for --test-seeds")
    parser.add_argument("--extend-test-dir", type=Path,
                        help="Include matching methods from a previous batch on disjoint seeds")
    parser.add_argument("--model-label", default="hrl")
    parser.add_argument("--reference-model-label", default="reference_hrl")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--greedy-diagnostics", action="store_true",
                        help="Include decision masks and the existing WIP TD change from Greedy in test traces")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.methods is not None or args.extend_test_dir is not None:
        if args.test_seeds is None or args.reuse_test_dir is not None:
            parser.error("--methods and --extend-test-dir require --test-seeds without --reuse-test-dir")
    if args.methods is not None and len(set(args.methods)) != len(args.methods):
        parser.error("--methods requires unique methods")
    if args.reuse_test_dir is not None:
        if args.test_seeds is None:
            parser.error("--reuse-test-dir requires --test-seeds")
        if len({args.model_label, args.reference_model_label, *METHODS[1:]}) != 4:
            parser.error("Model and rule labels must be distinct")
    if args.test_seeds is not None and (
        len(set(args.test_seeds)) != len(args.test_seeds)
        or any(not 0 <= seed < 2**32 for seed in args.test_seeds)
    ):
        parser.error("--test-seeds requires unique seeds in [0, 2**32)")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [sys.argv[0], "--config", str(args.config), "--device", args.device]
    import params

    cfg = params.configs
    if not cfg.hl_due_date_change_count:
        parser.error("The YAML must enable due-date events")
    weights = None
    if args.validation_rules:
        if args.weights is not None:
            parser.error("--validation-rules does not use upper-level weights")
        from train_hl_ppo_gate import validation_case_plan

        cases = validation_case_plan()
        methods = ("conditional", "periodic10")
    elif args.test_seeds is not None:
        cases = [(scenario, seed) for scenario in SCENARIOS for seed in args.test_seeds]
        methods = ("hrl",) if args.reuse_test_dir is not None else (args.methods or METHODS)
    else:
        if (cfg.hl_env_scenario != "mixed_base_urgent_burst" or cfg.hl_ppo_num_envs != 3
                or cfg.hl_ppo_instance_episodes < cfg.hl_ppo_updates):
            parser.error("Use a fixed mix3 due-date smoke YAML")
        cases = [(scenario, int(cfg.hl_ppo_train_seed) + 100_000 * slot)
                 for slot, scenario in enumerate(SCENARIOS)]
        methods = METHODS
    if "hrl" in methods:
        weights = args.weights or Path(cfg.hl_ppo_model_path.replace("\\", "/"))
        if not weights.is_file():
            parser.error(f"Missing upper-level checkpoint: {weights}")
    previous = (
        read_reference_cases(args.reuse_test_dir, cases, args.reference_model_label)
        if args.reuse_test_dir is not None else None
    )
    output_labels = [args.model_label if method == "hrl" else method for method in methods]
    if len(set(output_labels)) != len(output_labels):
        parser.error("Model and rule labels must be distinct")
    extension_rows = (
        read_extension_rows(args.extend_test_dir, output_labels, cases)
        if args.extend_test_dir is not None else []
    )
    if any((r["Decision_Interval"], r["Arrivals"], r["Due_Planned"]) !=
           (1, cfg.event_horizon, cfg.hl_due_date_change_count) for r in extension_rows):
        raise ValueError("Extension settings do not match the current interval, arrivals, or change count")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    test_mode = args.test_seeds is not None
    init_args = (args.config, args.device, weights, test_mode)
    job_args = (methods, args.output_dir, args.validation_rules or test_mode, args.reuse_test_dir,
                args.greedy_diagnostics)
    results = {}
    if args.workers == 1:
        initialize_worker(*init_args)
        for scenario, seed in cases:
            results[scenario, seed] = run_instance(scenario, seed, *job_args)
    else:
        from multiprocessing import get_context

        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(cases)), mp_context=get_context("spawn"),
            initializer=initialize_worker, initargs=init_args,
        ) as pool:
            futures = {pool.submit(run_instance, *case, *job_args): case for case in cases}
            for future in as_completed(futures):
                case = futures[future]
                results[case] = future.result()
                print(f"[{len(results)}/{len(cases)} instances] {case[0]} seed={case[1]}", flush=True)
    rows = []
    for case in cases:
        for row in results[case]:
            rows.append(dict(row, Method=args.model_label) if row["Method"] == "hrl" else row)
        if previous is not None:
            rows.extend(previous[(*case, method)] for method in METHODS)
    if extension_rows:
        rows.extend(extension_rows)
        rows.sort(key=lambda r: (SCENARIOS.index(r["Scenario"]), r["Seed"], output_labels.index(r["Method"])))
    write_csv(args.output_dir / "comparison.csv", rows)
    if test_mode:
        write_test_summary(args.output_dir, rows)


if __name__ == "__main__":
    main()
