"""Evaluate the existing 8-12 methods after changing all 40 directions to advance."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import compare_hl_due_date_smoke as sim

CONFIG = ROOT / "yaml_config/HLPPO_DueChange_8to12_State45_g1_l098.yml"
WEIGHTS = ROOT / "trained_weights/high_level/HLPPO_DueChange_8to12_State45_g1_l098_last.pth"
OUTPUT = HERE / "all_advance40"
PRIOR_PREFIX = "HLPPO_DueChange_8to12_"
PRIOR = {
    "hrl": (HERE / "last", "state45_last"),
    "conditional": (HERE.parent / (PRIOR_PREFIX + "State43_vs_conditional_test_seed1to10"), "conditional"),
    "conditional_advance70": (HERE.parent / (PRIOR_PREFIX + "conditional_advance70_test_seed1to10"), "conditional_advance70"),
    "periodic10": (HERE.parent / (PRIOR_PREFIX + "periodic10_test_seed1to10"), "periodic10"),
    "periodic15": (HERE.parent / (PRIOR_PREFIX + "periodic5_15_20_test_seed1to10"), "periodic15"),
}
PERIODIC = {"baseline": "periodic15", "urgent": "periodic10", "burst_cluster": "periodic10"}
METRICS = ("MK", "TD", "SC", "OBJ")


def methods(scenario):
    return (PERIODIC[scenario], "conditional", "conditional_advance70", "hrl")


def old_schedule(scenario, seed, method):
    path = PRIOR[method][0]
    if method in ("conditional", "periodic10") and seed <= 5 and not (path / f"{scenario}_seed{seed}_{method}_trace.csv").exists():
        path = HERE.parent / (PRIOR_PREFIX + "State40_test_seed1to5")
    return sim.read_reference_schedule(path, scenario, seed, method)


def run_matched_case(scenario, seed):
    reference = old_schedule(scenario, seed, "hrl")
    arrivals, plan = reference
    assert len(arrivals) == 160 and len(plan) == 40
    assert sum(direction == "advance" for _, direction, _ in plan) == 20
    expected = arrivals, tuple((t, "advance", fraction) for t, _, fraction in plan)
    for method in methods(scenario):
        if old_schedule(scenario, seed, method) != reference:
            raise RuntimeError(f"Previous workloads differ: {scenario}/{seed}/{method}")
    results = []
    for method in methods(scenario):
        stem = OUTPUT / "runs" / f"{scenario}_seed{seed}_{method}"
        summary = stem.with_name(stem.name + "_summary.csv")
        if summary.is_file():
            (raw,) = sim.read_csv(summary)
            schedule = sim.read_reference_schedule(stem.parent, scenario, seed, method)
            if schedule != expected or (raw["Scenario"], int(raw["Seed"]), raw["Method"]) != (scenario, seed, method):
                raise RuntimeError(f"Cached results do not match {scenario}/{seed}/{method}")
            row = {k: v if k in ("Scenario", "Method") else float(v) if k in (*METRICS, "ASD") else int(v)
                   for k, v in raw.items()}
            results.append(row)
            continue
        row, trace, due_events, schedule = sim.run_case(*sim._WORKER, scenario, seed, method)
        if schedule != expected:
            raise RuntimeError(f"Unexpected change to arrival times, due-event times or fractions: {scenario}/{seed}/{method}")
        sim.write_csv(stem.with_name(stem.name + "_trace.csv"), trace)
        sim.write_csv(stem.with_name(stem.name + "_due_events.csv"), due_events)
        sim.write_csv(summary, [row])
        print(f"{scenario} seed {seed} {method}: OBJ={row['OBJ']:.2f}, due applied {row['Due_Applied']}/40", flush=True)
        results.append(row)
    return results


def summarize(rows, paired):
    result = []
    for scenario in (*sim.SCENARIOS, "overall"):
        case_methods = methods(scenario) if scenario != "overall" else ("periodic_mixed", "conditional", "conditional_advance70", "hrl")
        for method in case_methods:
            group = [r for r in paired if (scenario == "overall" or r["Scenario"] == scenario)
                     and (r["Method"].startswith("periodic") if method == "periodic_mixed" else r["Method"] == method)]
            summary = dict(Scenario=scenario, Method=method, N=len(group))
            for prefix in ("Mixed", "All_Advance", "Delta"):
                for metric in METRICS:
                    values = [r[f"{prefix}_{metric}"] for r in group]
                    summary[f"{prefix}_{metric}_Mean"] = mean(values)
                    summary[f"{prefix}_{metric}_SD"] = stdev(values)
            result.append(summary)
    sim.write_csv(OUTPUT / "mixed_vs_all_advance_mean_std.csv", result)
    for r in result:
        print(f"{r['Scenario']} {r['Method']}: OBJ {r['Mixed_OBJ_Mean']:.2f} -> "
              f"{r['All_Advance_OBJ_Mean']:.2f}, delta {r['Delta_OBJ_Mean']:+.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)), choices=range(1, 11))
    args = parser.parse_args()
    source = yaml.safe_load(CONFIG.read_text(encoding="utf-8-sig"))
    assert (source["hl_due_date_change_count"], source["hl_due_date_advance_count"], source["hl_due_date_delay_count"]) == (40, 20, 20)
    assert (source["hl_due_date_k_normal_low"], source["hl_due_date_k_normal_high"]) == (8, 12)
    source.update(hl_due_date_advance_count=40, hl_due_date_delay_count=0, hl_ppo_model_path=str(WEIGHTS))
    config = OUTPUT / "evaluation.yml"
    if args.resume:
        if yaml.safe_load(config.read_text(encoding="utf-8")) != source:
            raise RuntimeError("Resume configuration differs from the saved evaluation configuration")
    else:
        (OUTPUT / "runs").mkdir(parents=True, exist_ok=False)
        config.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    planned = [(s, i) for i in sorted(set(args.seeds)) for s in sim.SCENARIOS]
    results = {}
    queued = []
    for s, i in planned:
        if all((OUTPUT / "runs" / f"{s}_seed{i}_{m}_summary.csv").is_file() for m in methods(s)):
            results[s, i] = run_matched_case(s, i)
        else:
            queued.append((s, i))
    if queued:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=sim.initialize_worker, initargs=(config, "cuda", WEIGHTS, True)) as pool:
            pending = {pool.submit(run_matched_case, *case): case for case in queued}
            for f in as_completed(pending):
                results[pending[f]] = f.result()
                print(f"Completed {len(results)}/{len(planned)} seeds/scenarios", flush=True)
    if len(planned) != 30:
        return
    rows = [r for s in sim.SCENARIOS for i in range(1, 11) for r in results[s, i]]
    assert len(rows) == 120
    sim.write_csv(OUTPUT / "all_advance_per_seed.csv", rows)
    prior = {(r["Scenario"], int(r["Seed"]), method): r
             for method, (path, label) in PRIOR.items() for r in sim.read_csv(path / "comparison.csv")
             if r["Method"] == label}
    paired = []
    for r in rows:
        key = r["Scenario"], r["Seed"], r["Method"]
        old = prior[key]
        paired.append(dict(Scenario=key[0], Seed=key[1], Method=key[2],
                           **{f"Mixed_{m}": float(old[m]) for m in METRICS},
                           **{f"All_Advance_{m}": r[m] for m in METRICS},
                           **{f"Delta_{m}": r[m]-float(old[m]) for m in METRICS}))
    sim.write_csv(OUTPUT / "mixed_vs_all_advance_paired.csv", paired)
    summarize(rows, paired)


if __name__ == "__main__":
    main()
