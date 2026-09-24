"""Compare greedy insertion, job reinsertion, and operation-level random swaps.

All methods use the same fixed-backbone insertion cases and exact evaluator.
The comparison intentionally uses a fixed number of search candidates rather
than a wall-clock cutoff, so runtime is approximately balanced without
silently stopping a method halfway through a schedule search.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_ARGV = list(sys.argv)

# params.py parses sys.argv at import time. Keep only the project config while
# importing the benchmark modules, then parse this script's arguments later.
_bootstrap = argparse.ArgumentParser(add_help=False)
_bootstrap.add_argument("--config", default="")
_bootstrap_args, _ = _bootstrap.parse_known_args(ORIGINAL_ARGV[1:])
if not _bootstrap_args.config:
    candidates = sorted(ROOT.rglob("train_ll_referencePPO.yml"))
    if candidates:
        _bootstrap_args.config = str(candidates[0])
    else:
        # The repository currently keeps the lower-level defaults in the HLPPO
        # smoke config rather than a separate train_ll_referencePPO file.
        _bootstrap_args.config = str(
            ROOT / "yaml_config" / "HLPPO_smoke_3scenarios_fixed100.yml"
        )
sys.argv = [ORIGINAL_ARGV[0], "--config", _bootstrap_args.config]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

import run_urgent_insertion_benchmark as benchmark
import optimize_insertion as optimizer
from insertion_search_variants import due_date_only


MK_WEIGHT = 0.5
TD_WEIGHT = 0.5


def _full_evaluate(state):
    return optimizer.fast_evaluate(state, mw=MK_WEIGHT, tw=TD_WEIGHT)


def _metric(evaluation) -> float:
    """Shared 0.5 MK + 0.5 TD acceptance objective."""
    return float(evaluation.objective)


def _old_order_preserved(initial, state) -> bool:
    for machine, sequence in enumerate(state.machine_sequences):
        old_now = [key for key in sequence if key in state.old_keys]
        old_initial = [key for key in initial.machine_sequences[machine]
                       if key in state.old_keys]
        if old_now != old_initial:
            return False
    return True


def _greedy(initial):
    state, _ = due_date_only(initial)
    evaluation = _full_evaluate(state)
    return state, evaluation, {"construction_evaluations": "greedy"}


def _job_reinsert(initial, passes: int, max_candidates: int | None):
    """Remove tardiest new jobs and reinsert them as complete jobs."""
    state, _ = due_date_only(initial)
    current = _full_evaluate(state)
    accepted = 0
    candidate_count = 0

    for _ in range(max(1, int(passes))):
        tardy_jobs = []
        for jid in state.new_job_ids:
            completion = current.completion.get(int(jid), 0.0)
            due = float(state.ops[state.job_sequences[jid][0]].due)
            tardy_jobs.append((max(0.0, completion - due), int(jid)))
        tardy_jobs = [item for item in tardy_jobs if item[0] > 0.0]
        tardy_jobs.sort(key=lambda item: (-item[0], item[1]))
        if not tardy_jobs:
            break
        if max_candidates is not None:
            tardy_jobs = tardy_jobs[:max(1, int(max_candidates))]

        best_state = state
        best_evaluation = current
        for _, target_jid in tardy_jobs:
            candidate_count += 1
            removed = state.remove_new_jobs([target_jid])
            try:
                reinserted, _ = optimizer.search(
                    removed,
                    job_order=[target_jid],
                    incremental=False,
                    mk_weight=MK_WEIGHT,
                    td_weight=TD_WEIGHT,
                )
            except RuntimeError:
                continue
            reinserted_evaluation = _full_evaluate(reinserted)
            if _metric(reinserted_evaluation) < _metric(best_evaluation):
                best_state = reinserted
                best_evaluation = reinserted_evaluation

        if _metric(best_evaluation) >= _metric(current):
            break
        state = best_state
        current = best_evaluation
        accepted += 1

    return state, current, {
        "job_reinsert_candidates": candidate_count,
        "job_reinsert_passes": accepted,
    }


def _swap_pairs(state) -> list[tuple[int, int]]:
    """Return same-machine OP pairs that preserve the old backbone order."""
    pairs = []
    for machine, sequence in enumerate(state.machine_sequences):
        for left_position in range(len(sequence) - 1):
            left = sequence[left_position]
            for right_position in range(left_position + 1, len(sequence)):
                right = sequence[right_position]
                if left in state.locked_keys or right in state.locked_keys:
                    continue
                if left in state.old_keys and right in state.old_keys:
                    continue
                # A non-adjacent swap must not leap over another old OP;
                # otherwise that intervening OP would change old-backbone order.
                between = sequence[left_position + 1:right_position]
                if (left in state.old_keys or right in state.old_keys) and any(
                    key in state.old_keys for key in between
                ):
                    continue
                pairs.append((machine, left_position, right_position))
    return pairs


def _relocation_clone(state, key, machine: int, position: int):
    """Move one active new OP to another eligible machine/queue position."""
    candidate = optimizer.insertion_clone(state)
    source_machine = candidate.machine_by_key.get(key)
    if source_machine is None:
        raise RuntimeError(f"Operation {key} is not assigned")
    try:
        candidate.machine_sequences[int(source_machine)].remove(key)
    except ValueError as exc:
        raise RuntimeError(f"Operation {key} is missing from its machine queue") from exc
    candidate.machine_sequences[int(machine)].insert(int(position), key)
    candidate.machine_by_key[key] = int(machine)
    return candidate


def _random_relocation_moves(state, rng, limit: int):
    """Return random unique relocation moves for active new operations only."""
    if limit <= 0:
        return []

    moves = []
    new_keys = sorted(
        key for key in state.new_keys
        if key in state.active_keys and key not in state.locked_keys
    )
    for key in new_keys:
        source_machine = state.machine_by_key.get(key)
        if source_machine is None:
            continue
        source_position = state.machine_sequences[int(source_machine)].index(key)
        base = optimizer.insertion_clone(state)
        base.machine_sequences[int(source_machine)].remove(key)
        for machine, position in benchmark._candidate_positions(base, key, 0):
            if int(machine) == int(source_machine) and int(position) == int(source_position):
                continue
            moves.append((key, int(machine), int(position)))

    if not moves:
        return []
    rng.shuffle(moves)
    selected = moves[:min(int(limit), len(moves))]
    while len(selected) < int(limit):
        selected.append(rng.choice(moves))
    return selected


def _swap_search(
    initial,
    state,
    *,
    current=None,
    seed: int,
    candidates: int,
    passes: int,
    continue_on_stagnation: bool = False,
):
    """Best-of-K swaps, filling a shortfall with new-OP relocations."""
    rng = random.Random(int(seed))
    if current is None:
        current = _full_evaluate(state)
    evaluated = 0
    swap_evaluated = 0
    relocation_evaluated = 0
    swaps_accepted = 0
    relocations_accepted = 0

    for _ in range(max(1, int(passes))):
        pairs = _swap_pairs(state)
        target = int(candidates)
        if target <= 0 or len(pairs) <= target:
            selected_pairs = list(pairs)
        else:
            selected_pairs = rng.sample(pairs, k=target)

        selected = [("swap", pair) for pair in selected_pairs]
        if target > 0 and len(selected_pairs) < target:
            relocation_moves = _random_relocation_moves(
                state,
                rng,
                target - len(selected_pairs),
            )
            selected.extend(("relocate", move) for move in relocation_moves)
        if not selected:
            break
        rng.shuffle(selected)
        best_state = state
        best_evaluation = current
        best_kind = None
        for kind, payload in selected:
            if kind == "swap":
                machine, left_position, right_position = payload
                candidate = state.clone()
                sequence = candidate.machine_sequences[machine]
                sequence[left_position], sequence[right_position] = (
                    sequence[right_position], sequence[left_position]
                )
            else:
                key, machine, position = payload
                candidate = _relocation_clone(state, key, machine, position)
            evaluation = _full_evaluate(candidate)
            evaluated += 1
            if kind == "swap":
                swap_evaluated += 1
            else:
                relocation_evaluated += 1
            if not evaluation.feasible:
                continue
            if _metric(evaluation) < _metric(best_evaluation):
                best_state = candidate
                best_evaluation = evaluation
                best_kind = kind
        if _metric(best_evaluation) >= _metric(current):
            if continue_on_stagnation:
                continue
            break
        state = best_state
        current = best_evaluation
        if best_kind == "swap":
            swaps_accepted += 1
        elif best_kind == "relocate":
            relocations_accepted += 1

    if not _old_order_preserved(initial, state):
        raise AssertionError("Local search changed old-operation relative order")
    return state, current, {
        "candidate_evaluations": evaluated,
        "swap_evaluations": swap_evaluated,
        "relocation_evaluations": relocation_evaluated,
        "swaps_accepted": swaps_accepted,
        "relocations_accepted": relocations_accepted,
    }


def _random_insertion(initial, seed: int):
    """Insert in greedy's order while sampling positions without scoring.

    The random method uses the same due-date job order and complete candidate
    position set as greedy. It samples one candidate directly instead of
    comparing MK/TD. A cycle-only check is applied only to the sampled
    candidate; it does not evaluate or rank alternative candidates.
    """
    rng = random.Random(int(seed))
    state = initial.clone()
    job_order = sorted(
        state.new_job_ids,
        key=lambda jid: (
            float(state.ops[state.job_sequences[jid][0]].due),
            int(jid),
        ),
    )
    cycle_checks = 0

    for jid in job_order:
        for key in state.job_sequences[jid]:
            candidates = benchmark._candidate_positions(state, key, 0)
            if not candidates:
                raise RuntimeError(f"No eligible machine for {key}")

            remaining = list(candidates)
            while remaining:
                candidate_index = rng.randrange(len(remaining))
                machine, position = remaining.pop(candidate_index)
                candidate = optimizer.insertion_clone(state)
                candidate.insert_new_op(key, machine, position)
                cycle_checks += 1
                order, _, _ = benchmark._topological_order(candidate)
                if order is None:
                    continue
                state = candidate
                break
            else:
                raise RuntimeError(
                    f"No acyclic random insertion for {key}"
                )

    if not _old_order_preserved(initial, state):
        raise AssertionError("Random insertion changed old-operation relative order")
    current = _full_evaluate(state)
    if not current.feasible:
        raise RuntimeError(f"Random insertion produced an infeasible schedule: {current.reason}")
    return state, current, {
        "construction_evaluations": 0,
        "construction_cycle_checks": cycle_checks,
    }


def _run_method(initial, method: str, args, seed: int):
    started = time.perf_counter()
    if method == "greedy":
        state, evaluation, stats = _greedy(initial)
    elif method == "greedy_job_reinsert":
        state, evaluation, stats = _job_reinsert(
            initial,
            passes=args.job_reinsert_passes,
            max_candidates=args.job_reinsert_max_candidates or None,
        )
    elif method == "greedy_swap":
        state, evaluation, stats = _greedy(initial)
        state, evaluation, swap_stats = _swap_search(
            initial,
            state,
            current=evaluation,
            seed=seed + 101,
            candidates=args.swap_candidates,
            passes=args.swap_passes,
            continue_on_stagnation=args.swap_continue_on_stagnation,
        )
        stats.update(swap_stats)
    elif method == "random_swap":
        state, evaluation, stats = _random_insertion(initial, seed + 7_919)
        state, evaluation, swap_stats = _swap_search(
            initial,
            state,
            current=evaluation,
            seed=seed + 211,
            candidates=args.random_swap_candidates,
            passes=args.random_swap_passes,
            continue_on_stagnation=args.swap_continue_on_stagnation,
        )
        stats.update(swap_stats)
    else:
        raise ValueError(method)
    runtime_ms = (time.perf_counter() - started) * 1000.0
    return state, evaluation, runtime_ms, stats


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        if int(row["feasible"]):
            grouped[row["method"]].append(row)
    result = []
    for method, rows in sorted(grouped.items()):
        td = np.asarray([float(row["td_total"]) for row in rows])
        mk = np.asarray([float(row["mk"]) for row in rows])
        runtime = np.asarray([float(row["runtime_ms"]) for row in rows])
        result.append({
            "method": method,
            "cases": len(rows),
            "td_mean": float(td.mean()),
            "td_std": float(td.std()),
            "runtime_ms_mean": float(runtime.mean()),
            "runtime_ms_std": float(runtime.std()),
            "runtime_ms_median": float(np.median(runtime)),
            "mk_mean": float(mk.mean()),
            "mk_std": float(mk.std()),
            "swap_evaluations_mean": float(np.mean([
                float(row["swap_evaluations"]) for row in rows
            ])),
            "relocation_evaluations_mean": float(np.mean([
                float(row["relocation_evaluations"]) for row in rows
            ])),
            "candidate_evaluations_mean": float(np.mean([
                float(row["candidate_evaluations"]) for row in rows
            ])),
        })
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=_bootstrap_args.config)
    parser.add_argument("--reference-model-path", default="trained_weights/lower_level/referencePPO.pth")
    parser.add_argument("--output-dir", default="analysis_results/greedy_swap_comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--init-jobs", nargs="+", type=int, default=[50])
    parser.add_argument("--new-jobs", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--due-mode", choices=("legacy_k", "mk_alpha"),
                        default="legacy_k")
    parser.add_argument("--due-groups", nargs="+", default=["urgent", "normal"])
    parser.add_argument("--urgent-k-low", type=float, default=-1.0)
    parser.add_argument("--urgent-k-high", type=float, default=1.0)
    parser.add_argument("--normal-k-low", type=float, default=1.0)
    parser.add_argument("--normal-k-high", type=float, default=3.0)
    parser.add_argument("--due-alpha-low", type=float, default=-2.0)
    parser.add_argument("--due-alpha-high", type=float, default=1.0)
    parser.add_argument("--job-reinsert-passes", "--repair-passes",
                        dest="job_reinsert_passes", type=int, default=2)
    parser.add_argument(
        "--job-reinsert-max-candidates", "--repair-max-candidates",
        dest="job_reinsert_max_candidates", type=int, default=0,
                        help="0 means all tardy new jobs; otherwise use this cap.")
    parser.add_argument("--swap-candidates", type=int, default=50,
                        help="Random same-machine OP-swap candidates per pass.")
    parser.add_argument("--swap-passes", type=int, default=50)
    parser.add_argument("--swap-continue-on-stagnation", action="store_true",
                        help="Keep evaluating later swap passes after no improvement.")
    parser.add_argument("--random-swap-candidates", type=int, default=50,
                        help="Candidate count per pass for random-insertion swap.")
    parser.add_argument("--random-swap-passes", type=int, default=60,
                        help="Pass count for random-insertion swap.")
    parser.add_argument(
        "--methods", nargs="+",
        choices=("greedy", "greedy_job_reinsert", "greedy_swap", "random_swap"),
        default=("greedy", "greedy_job_reinsert", "greedy_swap", "random_swap"),
        help="Methods to run; defaults to the complete comparison.",
    )
    parser.add_argument("--skip-gantt", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args(ORIGINAL_ARGV[1:])
    methods = tuple(args.methods)
    if (
        args.job_reinsert_passes < 1
        or args.swap_passes < 1
        or args.swap_candidates < 0
        or args.random_swap_passes < 1
        or args.random_swap_candidates < 0
    ):
        raise ValueError(
            "job-reinsert/swap search parameters must be non-negative "
            "with positive passes"
        )
    if args.due_mode == "mk_alpha" and args.due_alpha_low >= args.due_alpha_high:
        raise ValueError("due-alpha-low must be smaller than due-alpha-high")

    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    output = output / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    print(f"[OUTPUT] {output}", flush=True)

    ppo = benchmark._load_policy(ROOT / args.reference_model_path, stability_enabled=False)
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    gantt_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)

    case_count = 0
    for seed in args.seeds:
        for init_jobs in args.init_jobs:
            base = benchmark._initial_case(ppo, int(seed), int(init_jobs))
            for new_jobs in args.new_jobs:
                group = benchmark._new_group(int(seed), int(init_jobs), int(new_jobs))
                case_specs = []
                if args.due_mode == "mk_alpha":
                    rng = np.random.default_rng(
                        int(seed) * 2_000_003
                        + int(init_jobs) * 20_011
                        + int(new_jobs) * 211
                    )
                    alpha = float(rng.uniform(
                        args.due_alpha_low, args.due_alpha_high
                    ))
                    case_specs.append(("mk_alpha", 0.0, alpha))
                else:
                    for due_group in args.due_groups:
                        if due_group == "urgent":
                            low, high = args.urgent_k_low, args.urgent_k_high
                        elif due_group == "normal":
                            low, high = args.normal_k_low, args.normal_k_high
                        else:
                            raise ValueError(f"unknown due group: {due_group}")
                        rng = np.random.default_rng(
                            int(seed) * 2_000_003
                            + int(init_jobs) * 20_011
                            + int(new_jobs) * 211
                            + (17 if due_group == "urgent" else 31)
                        )
                        case_specs.append((
                            due_group,
                            float(rng.uniform(low, high)),
                            None,
                        ))
                for due_group, k_value, alpha in case_specs:
                    due_by_job, _, _ = benchmark._new_due_schedule(
                        base, group, k_value, alpha=alpha
                    )
                    initial = benchmark._make_state(base, group, due_by_job)
                    due_token = (
                        f"a{alpha:.6f}" if alpha is not None
                        else f"k{k_value:.6f}"
                    ).replace("-", "m").replace(".", "p")
                    case_id = (
                        f"seed{seed:02d}_init{init_jobs}_new{new_jobs}_"
                        f"{due_group}_{due_token}"
                    )
                    case_count += 1
                    case_rows = {"before": benchmark._state_rows(
                        initial, _full_evaluate(initial), "before"
                    )}
                    for method in methods:
                        try:
                            state, evaluation, runtime_ms, stats = _run_method(
                                initial, method, args, int(seed) * 1000 + int(new_jobs)
                            )
                            if not evaluation.feasible:
                                raise RuntimeError(evaluation.reason)
                            if not _old_order_preserved(initial, state):
                                raise AssertionError("old order invariant failed")
                            row = {
                                "case_id": case_id,
                                "seed": int(seed),
                                "init_jobs": int(init_jobs),
                                "new_jobs": int(new_jobs),
                                "due_group": due_group,
                                "due_mode": args.due_mode,
                                "k": k_value,
                                "due_alpha": "" if alpha is None else alpha,
                                "method": method,
                                "feasible": 1,
                                "runtime_ms": runtime_ms,
                                "mk": float(evaluation.mk),
                                "td_old": float(evaluation.td_old),
                                "td_new": float(evaluation.td_new),
                                "td_total": float(evaluation.td_total),
                                "objective": float(evaluation.objective),
                                "job_reinsert_candidates": stats.get(
                                    "job_reinsert_candidates", 0
                                ),
                                "job_reinsert_passes": stats.get(
                                    "job_reinsert_passes", 0
                                ),
                                "swap_evaluations": stats.get("swap_evaluations", 0),
                                "relocation_evaluations": stats.get(
                                    "relocation_evaluations", 0
                                ),
                                "candidate_evaluations": stats.get(
                                    "candidate_evaluations", 0
                                ),
                                "swaps_accepted": stats.get("swaps_accepted", 0),
                                "relocations_accepted": stats.get(
                                    "relocations_accepted", 0
                                ),
                                "construction_evaluations": stats.get("construction_evaluations", ""),
                                "construction_cycle_checks": stats.get("construction_cycle_checks", ""),
                                "notes": "",
                            }
                            details = benchmark._state_rows(state, evaluation, method)
                            case_rows[method] = details
                            detail_rows.extend(benchmark._detail_rows(
                                base, case_id, method, "after", details
                            ))
                            print(
                                f"[CASE {case_count}] {case_id} {method}: "
                                f"TD={evaluation.td_total:.2f} "
                                f"time={runtime_ms:.1f}ms",
                                flush=True,
                            )
                        except Exception as exc:
                            row = {
                                "case_id": case_id,
                                "seed": int(seed),
                                "init_jobs": int(init_jobs),
                                "new_jobs": int(new_jobs),
                                "due_group": due_group,
                                "due_mode": args.due_mode,
                                "k": k_value,
                                "due_alpha": "" if alpha is None else alpha,
                                "method": method,
                                "feasible": 0,
                                "runtime_ms": "",
                                "mk": "",
                                "td_old": "",
                                "td_new": "",
                                "td_total": "",
                                "objective": "",
                                "job_reinsert_candidates": "",
                                "job_reinsert_passes": "",
                                "swap_evaluations": "",
                                "relocation_evaluations": "",
                                "candidate_evaluations": "",
                                "swaps_accepted": "",
                                "relocations_accepted": "",
                                "construction_evaluations": "",
                                "construction_cycle_checks": "",
                                "notes": f"{type(exc).__name__}: {exc}",
                            }
                            print(f"[FAIL] {case_id} {method}: {row['notes']}", flush=True)
                        summary_rows.append(row)
                    before = case_rows["before"]
                    detail_rows.extend(benchmark._detail_rows(
                        base, case_id, "before", "before", before
                    ))
                    if int(seed) == int(args.seeds[0]) and not args.skip_gantt:
                        gantt_dir = output / "gantt"
                        gantt_dir.mkdir(exist_ok=True)
                        benchmark._plot_case(
                            gantt_dir / f"{case_id}.png",
                            base,
                            case_id,
                            case_rows,
                        )

    fields = list(summary_rows[0]) if summary_rows else []
    _write_csv(output / "summary.csv", summary_rows)
    _write_csv(output / "method_summary.csv", _aggregate(summary_rows))
    _write_csv(output / "schedule_details.csv", detail_rows)
    (output / "manifest.json").write_text(json.dumps({
        "methods": methods,
        "seeds": args.seeds,
        "init_jobs": args.init_jobs,
        "new_jobs": args.new_jobs,
        "due_mode": args.due_mode,
        "due_groups": args.due_groups,
        "due_alpha_low": args.due_alpha_low,
        "due_alpha_high": args.due_alpha_high,
        "job_reinsert_passes": args.job_reinsert_passes,
        "job_reinsert_max_candidates": args.job_reinsert_max_candidates,
        "swap_candidates": args.swap_candidates,
        "swap_passes": args.swap_passes,
        "swap_continue_on_stagnation": args.swap_continue_on_stagnation,
        "random_swap_candidates": args.random_swap_candidates,
        "random_swap_passes": args.random_swap_passes,
        "swap_shortfall_fallback": "random_new_op_relocation",
        "search_timeout": None,
        "comparison_note": "Fixed candidate counts; no wall-clock cutoff.",
    }, indent=2), encoding="utf-8")
    print(f"[DONE] cases={case_count} output={output}", flush=True)
    for row in _aggregate(summary_rows):
        print(
            f"[MEAN] {row['method']}: TD={row['td_mean']:.2f} "
            f"runtime={row['runtime_ms_mean']:.1f}ms "
            f"median={row['runtime_ms_median']:.1f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
