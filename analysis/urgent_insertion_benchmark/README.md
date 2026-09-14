# Urgent Insertion Benchmark

## Optimization Experiments (2026-09-06)

`optimize_insertion.py` is the separate optimization runner. It preserves
the historical benchmark implementation/results and never retrains PPO.
All methods retain the same old-assignment/order/time constraints and
the original `0.5 MK + 0.5 TD` objective.

```cmd
"C:\Users\123\anaconda3\envs\newest_environment\python.exe" analysis\urgent_insertion_benchmark\optimize_insertion.py --methods inc_all inc_dual_local greedy_insertion frontier2
```

Defaults are seeds 1-10, 50 initial jobs, 1/3/5 new jobs, both due groups.
Use `--seeds 11 12 13 14 15` for the separate holdout sweep.
Each result is saved immediately, with full schedule details for newer runs.
Runtime excludes file output and the independent full-DAG audit.

`incremental_evaluation.py` only supports construction of the next operation
in an incomplete new job. It is not used to evaluate removal/relocation,
where advancing operations would invalidate monotone delay propagation.

Run `test_optimization.py` for small cycle, locked-operation, signature and
evaluator regression tests. `consolidate_optimization.py` consolidates complete
sweeps into `analysis_results/insertion_optimization/comparison_all.csv` and
`optimization_report.md`; incomplete/smoke runs are excluded.

Historical `_state_signature` ignores old positions and can merge distinct
gaps. Experimental Beam methods use the complete machine queue as a signature.
Historical results are not silently relabeled as corrected Beam results.

This benchmark is independent of `hrl_main.py` and the dynamic event
environment. It evaluates urgent-job insertion on a fixed old schedule
backbone.

## Model and Case Construction

- `referencePPO.pth` creates the common old schedule backbone.
- The old machine assignment and old relative machine order are fixed for the
  insertion methods.
- The default MK-only benchmark uses seeds 1-30, 40 initial jobs and 5/10/20
  inserted jobs (90 cases). Each seed/job-count case samples one shared `alpha`.
- No `t_cut` is applied.  The reference-PPO initial schedule is built from
  time zero and becomes the complete old backbone; all new jobs arrive at
  time zero.
- Initial-job due dates use `range3_tight`.
- The default due parameter is `alpha ~ Uniform(-0.1, 1.5)`.
  `--due-k-low/high` are retained for compatibility and unused in `mk_work` mode.
- New due dates are generated as
  `due = alpha * initial_MK`.
- Pass `--due-mode legacy_k --random-cases` to reproduce the historical
  urgent/normal due-group sampling.
- The same old schedule, processing times, due dates, and new-job batch are
  used by every method in a case.

## Compared Methods

The current runner defaults to, and accepts, these four methods:

1. `greedy_insertion`, one incremental construction ordered by ascending due date only, without post-construction relocation.
2. `tabu_insertion`, Tabu Search initialized from the greedy insertion solution.
3. `ga_insertion`, genetic algorithm search within the fixed old backbone.
4. `full_ppo_reference`, full time-zero rescheduling with `referencePPO.pth`.

`insertion` remains an alias for `greedy_insertion`. Historical method names
remain supported in report regeneration, not in the current `--methods` CLI.
The current run needs only the reference checkpoint, not the stability checkpoint.

For shortlist ablations, analysis-only methods are accepted explicitly but are
not part of the default method list:

- `greedy_insertion_no_relocate` retains the previous multi-start incremental
  construction and stops before post-construction relocation.
- `greedy_insertion_due_only` runs one incremental construction with new jobs
  ordered by ascending due date only; job id is used only for deterministic
  ties.
- `greedy_insertion_random_only` runs one incremental construction with one
  seeded random permutation of the new-job order.
- `greedy_insertion_random_shortlist` runs the same construction and relocate
  sweep, but samples a seeded uniform shortlist from all legal positions
  instead of ranking positions by the finish/delay proxy. It does not force
  one position per machine; every sampled position is still checked by the
  exact evaluator.
- `tabu_insertion_random_shortlist` is retained as an explicit alias for the
  official random-shortlist Tabu Search.

Use these methods with the same seeds and cases to separate the gain from
relocation itself from the effect of the heuristic shortlist.

### Tabu Search Configuration

`tabu_insertion` starts from the complete `greedy_insertion` solution and
maintains one current solution plus the best solution found so far. Each
neighbor relocates one new operation to a legal machine queue position; old
machine assignments and old relative order remain fixed. Candidate positions
are now sampled uniformly with a seeded RNG instead of being ranked by the
finish/delay proxy. A reverse location move is tabu for a bounded tenure,
while an aspiration rule allows a tabu move that creates a new global best.
Worsening moves are allowed so the search can leave a greedy local optimum.
The fitness is fixed at `0.5 * MK + 0.5 * TD`.

Defaults are `--tabu-iterations 100 --tabu-tenure 10`, with at most 150
candidate moves per iteration, 20 sampled new operations, and 8 shortlisted
positions per operation. Use `--tabu-max-candidate-moves 0` or
`--tabu-op-sample 0` to remove the corresponding cap. The row notes in
`summary.csv` record candidate evaluations, tabu rejections, aspiration
overrides, accepted worsening moves, and the best iteration. The old proxy
selector remains available to direct Python callers with
`position_selection="proxy"`, but is no longer the official method.

### GA Configuration

Each fixed new-operation gene is a `(machine, gap, priority)` triple. Gaps
are sorted by job and machine; priority orders operations within a gap.
Initialization samples a randomized topological interleaving of the fixed
old precedence DAG and new job chains, emitting locked old nodes before new
operations. It randomly assigns eligible machines, encodes each gap as the
number of preceding old operations on that machine, and derives priorities
from the sampled order. This constructs feasible random individuals without
unbounded rejection, greedy seeding, or objective optimization.
Every offspring undergoes gap-sort repair and a cycle check. If infeasible,
the GA first tries deterministic cycle-edge repair: it moves a new operation
across a machine edge on the detected cycle, using gap or priority order, and
then falls back to up to 30 mutation retries (configurable) and designated-
parent fallback if still infeasible. Duplicates are counted rather than
forcibly resampled forever. The run uses a fixed generation count with no
early stopping.

Defaults are `--ga-population-size 50 --ga-generations 100`,
`--ga-crossover-rate 0.8`,
`--ga-repair-attempts 30 --ga-elite-count 2`.
Mutation is sampled independently per gene at rate `1 / number_of_genes`.
When selected, the whole `(machine, gap, priority)` gene is regenerated;
the machine is sampled from that OP's eligible machines.
Parent and mate selection use min-max roulette sampling on the objective:
lower-objective chromosomes receive larger weights. Equal objectives fall
back to uniform sampling.
Initialization remains a uniformly random topological sampler and does not
seed from greedy or optimize the initial population.
The GA fitness is fixed at `0.5 * MK + 0.5 * TD`; it does not accept alternate
fitness weights. The solver uses the paired case seed.
GA parameters and weights are validated before checkpoint loading or case
generation. Solver statistics are JSON in the GA row's `summary.csv` notes.

### Historical Copied Beam Variants

These are experimental copies of the previous multi-start insertion method.
They keep its multi-start order generation and restricted local relocation,
but use a construction beam of width 3 or 5:

7. `inc_multistart_beam3_local`
8. `inc_multistart_beam5_local`

The TD-aware experimental copy is:

9. `inc_multistart_tdaware_local`, which unions the original time/delay
   shortlist with the 12 legal positions having the lowest exact total-TD
   delta before applying the same local relocation acceptance rule.

These variants are retained for historical analysis; they are not accepted
by the current benchmark runner's `--methods` option.

The expanded job-order experimental copy is:

10. `inc_multistart_order_local`, which keeps the same incremental search and
    local relocation but tries ten deterministic job-order rules plus four
    seeded-random orders before selecting the best complete objective.

11. `inc_multistart_oldtd_local`, which keeps the original job-order search and
    evaluates at most six time-proxy relocation positions plus six legal
    positions with the smallest exact old-job TD increase.

12. `inc_multistart_diverse_beam2_local`, which retains the best partial
    schedule and a second partial schedule with a sufficiently different
    new-OP machine/queue-anchor structure at each construction step.

## Example

From the repository root:

```powershell
rtk proxy C:\Users\123\anaconda3\envs\newest_environment\python.exe analysis\urgent_insertion_benchmark\run_urgent_insertion_benchmark.py --methods greedy_insertion tabu_insertion ga_insertion full_ppo_reference --tabu-iterations 100 --tabu-max-candidate-moves 150 --ga-population-size 20 --ga-generations 50
```

Greedy searches insertion positions; Tabu Search walks relocation neighbors;
GA searches machine/gap/priority genotypes.
All failures are recorded in `summary.csv` and `report.md`; no method is
silently replaced by another method.

## Outputs

- `summary.csv`: one row per case and method.
- `method_summary.csv`: mean/std across cases.
- `new_job_summary.csv`: mean/std by new-job count for MK, TD, runtime, old-job start-time shift, PPO flips, and PPO machine changes.
- `new_job_comparison.csv`: one wide comparison row for each of 5, 10, and 20 new jobs.
- `due_method_summary.csv`: method means by due group (`mk_work` by default).
- `due_newjob_comparison.csv`: retained-method columns including Tabu Search and GA, averaged
  over common feasible case IDs within each group. Absent legacy `ppo_append`
  does not reduce the paired count to zero; its columns remain blank.
- `top5_ppo_insertion_td_gap.csv`: up to five paired cases per insertion
  method (Greedy, Tabu Search, and GA), ranked by insertion TD minus reference-PPO TD.
  `comparison_method` identifies the ranking; legacy Greedy/append columns
  remain available. Neither pairing requires `ppo_append`.
- `schedule_details.csv`: operation-level schedules.
- `case_metadata.csv`: fixed case-generation metadata.
- `gantt/`: seed 1 only, with one multi-panel chart for each new-job count; new-job operations have black borders.
- `report.md`: generated comparison, including Tabu/GA labels and fixed-backbone wins.

## PPO Comparison

Use the existing insertion benchmark and PPO benchmark CSV files to generate a
paired comparison without rerunning scheduling:

```powershell
rtk proxy C:\Users\123\anaconda3\envs\newest_environment\python.exe analysis\urgent_insertion_benchmark\compare_with_ppo.py
```

The comparison is separated by inserted job count (`1`, `3`, `5`) and due
group (`Normal`, `Urgent`). It writes `paired_case_results.csv`,
`comparison_summary.csv`, `comparison_new1.csv`, `comparison_new3.csv`,
`comparison_new5.csv`, and `ppo_comparison_report.md` under the paired
comparison output directory.

The PPO methods are full time-zero rescheduling baselines, while insertion
methods preserve the old schedule backbone. Their TD and runtime values are
therefore useful for engineering comparison, but are not a strict
equal-feasible-domain comparison.
