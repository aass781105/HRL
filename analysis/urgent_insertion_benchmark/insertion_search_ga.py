"""Direct machine/gap/priority GA for a fixed old scheduling backbone."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
import random

import optimize_insertion as o


FITNESS_MK_WEIGHT = 0.5
FITNESS_TD_WEIGHT = 0.5


@dataclass(frozen=True)
class Gene:
    machine: int
    gap: int
    priority: float


@dataclass
class Individual:
    genes: tuple[Gene, ...]
    state: object
    evaluation: object


def _objective_selection_weights(population):
    """Return min-max roulette weights where lower objective is better."""
    objectives = [float(ind.evaluation.objective) for ind in population]
    lower = min(objectives)
    upper = max(objectives)
    if upper <= lower:
        return [1.0] * len(population)
    span = upper - lower
    epsilon = 1e-12
    return [max((upper - objective) / span, epsilon) for objective in objectives]


class Problem:
    def __init__(self, initial):
        self.initial = initial
        self.keys = tuple(sorted(initial.new_keys))
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.backbone = tuple(
            tuple(key for key in seq if key in initial.old_keys)
            for seq in initial.machine_sequences
        )
        self.eligible = tuple(
            tuple(m for m, pt in enumerate(initial.ops[key].pt_by_machine) if pt > 0)
            for key in self.keys
        )
        if any(not machines for machines in self.eligible):
            raise ValueError("Every new operation must have an eligible machine.")
        self.mk_weight = FITNESS_MK_WEIGHT
        self.td_weight = FITNESS_TD_WEIGHT
        self.old_state = initial.clone()
        self.old_state.machine_sequences = [list(seq) for seq in self.backbone]
        self.old_state.active_keys = set(initial.old_keys)
        self.old_state.machine_by_key = {
            key: initial.machine_by_key[key] for key in initial.old_keys
        }
        if not o.fast_evaluate(
            self.old_state, FITNESS_MK_WEIGHT, FITNESS_TD_WEIGHT
        ).feasible:
            raise ValueError("The old backbone must be feasible.")
        for m, seq in enumerate(self.backbone):
            prefix = initial.locked_prefix_len[m]
            if not 0 <= prefix <= len(seq):
                raise ValueError("Invalid locked prefix.")
            if any((key in initial.locked_keys) != (i < prefix) for i, key in enumerate(seq)):
                raise ValueError("Locked operations must form a machine prefix.")

    def repair(self, genes):
        """Sort gaps within each job/machine, retaining each OP's priority."""
        if len(genes) != len(self.keys):
            raise ValueError("Chromosome length must equal the number of new OPs.")
        result = list(genes)
        groups = defaultdict(list)
        for i, (key, gene) in enumerate(zip(self.keys, genes)):
            if gene.machine not in self.eligible[i]:
                raise ValueError("Gene selects an ineligible machine.")
            if not math.isfinite(gene.priority) or not 0 <= gene.priority < 1:
                raise ValueError("Priority must lie in [0, 1).")
            lower = self.initial.locked_prefix_len[gene.machine]
            if not lower <= gene.gap <= len(self.backbone[gene.machine]):
                raise ValueError("Gap is outside the unlocked backbone.")
            groups[key[0], gene.machine].append(i)
        for indices in groups.values():
            gaps = sorted(genes[i].gap for i in indices)
            for i, gap in zip(indices, gaps):
                result[i] = Gene(genes[i].machine, gap, genes[i].priority)
        return tuple(result)

    def decode(self, genes):
        state = self.old_state.clone()
        buckets = defaultdict(lambda: defaultdict(list))
        for key, gene in zip(self.keys, genes):
            buckets[gene.machine, gene.gap][key[0]].append(key)
            state.machine_by_key[key] = gene.machine
        state.active_keys.update(self.keys)
        for m, old in enumerate(self.backbone):
            queue = []
            for gap in range(len(old) + 1):
                chains = buckets.get((m, gap), {})
                ready = []
                for jid, chain in chains.items():
                    key = chain[0]
                    heapq.heappush(ready, (genes[self.index[key]].priority, key, jid, 0))
                # Only each job's next OP competes on priority inside a gap.
                while ready:
                    _, key, jid, pos = heapq.heappop(ready)
                    queue.append(key)
                    if pos + 1 < len(chains[jid]):
                        nxt = chains[jid][pos + 1]
                        heapq.heappush(ready, (genes[self.index[nxt]].priority, nxt, jid, pos + 1))
                if gap < len(old):
                    queue.append(old[gap])
            state.machine_sequences[m] = queue
        evaluation = o.fast_evaluate(
            state, FITNESS_MK_WEIGHT, FITNESS_TD_WEIGHT
        )
        return Individual(tuple(genes), state, evaluation)

    def random_feasible(self, rng):
        """Sample a topological order, then encode its gaps; no objective search."""
        nodes = set(self.initial.old_keys) | set(self.keys)
        successors = {key: set() for key in nodes}
        degree = dict.fromkeys(nodes, 0)
        for seq in [*self.initial.job_sequences.values(), *self.backbone]:
            for a, b in zip(seq, seq[1:]):
                if b not in successors[a]:
                    successors[a].add(b)
                    degree[b] += 1
        locked_ready, ready = [], []
        for key in sorted(nodes):
            if degree[key] == 0:
                (locked_ready if key in self.initial.locked_keys else ready).append(key)
        old_seen = [0] * len(self.backbone)
        genes = [None] * len(self.keys)
        visited = 0
        locked_left = len(self.initial.locked_keys)
        while locked_ready or ready:
            if locked_left:
                if not locked_ready:
                    raise ValueError("Locked operations depend on unlocked operations.")
                pos = rng.randrange(len(locked_ready))
                key = locked_ready[pos]
                locked_ready[pos] = locked_ready[-1]
                locked_ready.pop()
            else:
                if not ready:
                    raise ValueError("No eligible operation in the topological frontier.")
                pos = rng.randrange(len(ready))
                key = ready[pos]
                ready[pos] = ready[-1]
                ready.pop()
            visited += 1
            if key in self.initial.old_keys:
                old_seen[self.initial.machine_by_key[key]] += 1
                if key in self.initial.locked_keys:
                    locked_left -= 1
            else:
                i = self.index[key]
                m = rng.choice(self.eligible[i])
                genes[i] = Gene(m, old_seen[m], visited / (len(nodes) + 1))
            for nxt in sorted(successors[key]):
                degree[nxt] -= 1
                if degree[nxt] == 0:
                    (locked_ready if nxt in self.initial.locked_keys else ready).append(nxt)
        if visited != len(nodes):
            raise ValueError("Cycle in the input backbone/job constraints.")
        individual = self.decode(self.repair(tuple(genes)))
        if not individual.evaluation.feasible:
            raise RuntimeError("Random topological initialization produced an invalid schedule.")
        return individual

    def _precedence_graph(self, state):
        """Build the active precedence graph and label each edge source."""
        edge_types = defaultdict(set)
        for kind, sequences in (
            ("job", state.job_sequences.values()),
            ("machine", state.machine_sequences),
        ):
            for sequence in sequences:
                previous = None
                for key in sequence:
                    if key not in state.active_keys:
                        continue
                    if previous is not None:
                        edge_types[previous, key].add(kind)
                    previous = key
        successors = {key: set() for key in state.active_keys}
        for source, target in edge_types:
            successors[source].add(target)
        return successors, edge_types

    def cycle_edges(self, state):
        """Return one cycle as ``(source, target, edge_type)`` triples."""
        successors, edge_types = self._precedence_graph(state)
        color = {}
        for root in sorted(successors):
            if root in color:
                continue
            path = [root]
            positions = {root: 0}
            color[root] = 1
            stack = [(root, iter(sorted(successors[root])))]
            while stack:
                node, iterator = stack[-1]
                nxt = next(iterator, None)
                if nxt is None:
                    stack.pop()
                    color[node] = 2
                    positions.pop(node, None)
                    path.pop()
                elif color.get(nxt, 0) == 1:
                    cycle_nodes = path[positions[nxt]:]
                    cycle_pairs = zip(cycle_nodes, cycle_nodes[1:] + [nxt])
                    result = []
                    for source, target in cycle_pairs:
                        kinds = edge_types[source, target]
                        edge_type = next(iter(kinds)) if len(kinds) == 1 else "both"
                        result.append((source, target, edge_type))
                    return result
                elif nxt not in color:
                    color[nxt] = 1
                    positions[nxt] = len(path)
                    path.append(nxt)
                    stack.append((nxt, iter(sorted(successors[nxt]))))
        return []

    def cycle_indices(self, state):
        """Find new OPs on one actual directed cycle using iterative DFS."""
        keys = []
        for source, target, _ in self.cycle_edges(state):
            for key in (source, target):
                if key in self.index and key not in keys:
                    keys.append(key)
        return [self.index[key] for key in keys]

    def _move_relative_to(self, genes, state, moved, anchor, after):
        """Encode a local machine-order move for one new operation."""
        if moved not in self.index:
            return None
        machine = state.machine_by_key.get(moved)
        if machine is None or state.machine_by_key.get(anchor) != machine:
            return None
        moved_index = self.index[moved]
        moved_gene = genes[moved_index]
        if anchor in self.initial.old_keys:
            old_index = self.backbone[machine].index(anchor)
            gap = old_index + (1 if after else 0)
        else:
            anchor_gene = genes[self.index[anchor]]
            gap = anchor_gene.gap
        lower = self.initial.locked_prefix_len[machine]
        if not lower <= gap <= len(self.backbone[machine]):
            return None

        trial = list(genes)
        trial[moved_index] = Gene(machine, gap, moved_gene.priority)

        # When both operations share a gap, priorities encode their order.
        if anchor in self.index:
            members = [
                key for key in state.machine_sequences[machine]
                if key in self.index
                and trial[self.index[key]].machine == machine
                and trial[self.index[key]].gap == gap
            ]
            ordered = [key for key in members if key != moved]
            if anchor not in ordered:
                return None
            insert_at = ordered.index(anchor) + (1 if after else 0)
            ordered.insert(insert_at, moved)
            denominator = len(ordered) + 1
            for rank, key in enumerate(ordered, start=1):
                gene = trial[self.index[key]]
                trial[self.index[key]] = Gene(
                    gene.machine, gene.gap, rank / denominator
                )
        return tuple(trial)

    def _cycle_repair_candidates(self, child, evaluate):
        """Evaluate local machine-edge reversals for one infeasible child."""
        candidates = []
        seen = set()
        edges = self.cycle_edges(child.state)
        for source, target, edge_type in edges:
            if edge_type != "machine":
                continue
            moves = []
            if source in self.index:
                moves.append((source, target, True))
            if target in self.index:
                moves.append((target, source, False))
            for moved, anchor, after in moves:
                trial = self._move_relative_to(
                    child.genes, child.state, moved, anchor, after
                )
                if trial is None:
                    continue
                try:
                    repaired = self.repair(trial)
                except ValueError:
                    continue
                if repaired == child.genes or repaired in seen:
                    continue
                seen.add(repaired)
                candidate = evaluate(repaired)
                if not candidate.evaluation.feasible:
                    continue
                old_gene = child.genes[self.index[moved]]
                new_gene = repaired[self.index[moved]]
                distance = (
                    abs(new_gene.gap - old_gene.gap)
                    + abs(new_gene.priority - old_gene.priority)
                )
                candidates.append((distance, candidate))
        return candidates

    def repair_cycle(self, child, evaluate=None, max_moves=1):
        """Break a cycle by a bounded sequence of local machine-edge moves.

        The repair never changes an old operation. It moves new endpoints
        across machine edges on the detected cycle, preferring candidates
        that do not increase the remaining cycle size. ``evaluate`` is
        injectable so the GA can count every candidate evaluation.
        """
        evaluate = self.decode if evaluate is None else evaluate
        if max_moves < 1:
            return None
        current = child
        visited = {o.signature(child.state)}
        for _ in range(max_moves):
            candidates = []
            for distance, candidate in self._cycle_repair_candidates(current, evaluate):
                signature = o.signature(candidate.state)
                if signature in visited:
                    continue
                if candidate.evaluation.feasible:
                    return candidate
                cycle_size = len(self.cycle_edges(candidate.state))
                candidates.append((cycle_size, distance, candidate))
            if not candidates:
                return None
            current_cycle_size = len(self.cycle_edges(current.state))
            best_cycle_size, _, best = min(
                candidates, key=lambda item: (item[0], item[1])
            )
            if best_cycle_size > current_cycle_size:
                return None
            visited.add(o.signature(best.state))
            current = best
        if not candidates:
            return None
        return current if current.evaluation.feasible else None

    def _random_gene(self, index, rng):
        machine = rng.choice(self.eligible[index])
        gap = rng.randint(
            self.initial.locked_prefix_len[machine],
            len(self.backbone[machine]),
        )
        return Gene(machine, gap, rng.random())

    def mutate(self, genes, rng, indices=None, force_one=False):
        """Regenerate selected genes independently at probability 1 / n."""
        if not genes:
            return genes
        candidates = list(range(len(genes))) if indices is None else list(indices)
        if not candidates:
            return tuple(genes)
        mutation_rate = 1.0 / len(genes)
        result = list(genes)
        mutated = []
        for index in candidates:
            if rng.random() < mutation_rate:
                result[index] = self._random_gene(index, rng)
                mutated.append(index)
        if force_one and not mutated:
            index = rng.choice(candidates)
            result[index] = self._random_gene(index, rng)
        return tuple(result)


def solve(initial, seed, population_size=50, generations=100,
          crossover_rate=0.8, repair_attempts=30,
          elite_count=2):
    if population_size < 2 or generations < 0:
        raise ValueError("GA requires population_size >= 2 and generations >= 0.")
    if not 1 <= elite_count < population_size or repair_attempts < 0:
        raise ValueError("Invalid GA elite/repair settings.")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("Crossover probability must be in [0, 1].")
    rng = random.Random(seed)
    problem = Problem(initial)
    mutation_rate = 1.0 / len(problem.keys) if problem.keys else 0.0
    population = [problem.random_feasible(rng) for _ in range(population_size)]
    stats = dict(population_size=population_size, generations=0, evaluations=population_size,
                 offspring=0, initially_infeasible=0, gap_repair_changed=0,
                 gap_repair_success=0, mutation_repair_attempts=0,
                 mutation_repair_success=0, parent_fallbacks=0,
                 cycle_edge_repair_cases=0, cycle_edge_repair_success=0,
                 initialization="random_topological_no_greedy", history=[],
                 seed=seed, requested_generations=generations,
                 crossover_rate=crossover_rate, mutation_rate=mutation_rate,
                 repair_attempts=repair_attempts,
                 selection="objective_minmax_weighted",
                 elite_count=elite_count,
                 mk_weight=FITNESS_MK_WEIGHT, td_weight=FITNESS_TD_WEIGHT)

    def rank(ind):
        ev = ind.evaluation
        return ev.objective, ev.mk, ev.td_total

    def snapshot(generation):
        stats['history'].append(dict(
            generation=generation, best_objective=min(rank(ind)[0] for ind in population),
            unique_schedules=len({o.signature(ind.state) for ind in population})))

    def evaluate(genes):
        stats['evaluations'] += 1
        return problem.decode(genes)

    snapshot(0)
    for generation in range(1, generations + 1):
        population.sort(key=rank)
        selection_weights = _objective_selection_weights(population)
        children = population[:elite_count]
        while len(children) < population_size:
            parent = rng.choices(population, weights=selection_weights, k=1)[0]
            mate = rng.choices(population, weights=selection_weights, k=1)[0]
            genes = parent.genes
            if rng.random() < crossover_rate:
                genes = tuple(a if rng.random() < 0.5 else b for a, b in zip(parent.genes, mate.genes))
            genes = problem.mutate(genes, rng)
            stats['offspring'] += 1
            repaired = problem.repair(genes)
            changed = repaired != genes
            stats['gap_repair_changed'] += int(changed)
            child = evaluate(repaired)
            if child.evaluation.feasible:
                stats['gap_repair_success'] += int(changed)
            else:
                stats['initially_infeasible'] += 1
                repaired_directly = False
                if repair_attempts:
                    stats['cycle_edge_repair_cases'] += 1
                    direct = problem.repair_cycle(
                        child, evaluate=evaluate, max_moves=repair_attempts
                    )
                    if direct is not None:
                        child = direct
                        stats['cycle_edge_repair_success'] += 1
                        repaired_directly = True
                if not repaired_directly:
                    for _ in range(repair_attempts):
                        targets = problem.cycle_indices(child.state)
                        if not targets:
                            break
                        repaired = problem.repair(
                            problem.mutate(child.genes, rng, targets, force_one=True)
                        )
                        stats['mutation_repair_attempts'] += 1
                        child = evaluate(repaired)
                        if child.evaluation.feasible:
                            stats['mutation_repair_success'] += 1
                            break
                if not child.evaluation.feasible:
                    stats['parent_fallbacks'] += 1
                    child = parent
            children.append(child)
        population = children
        stats['generations'] = generation
        snapshot(generation)
    best = min(population, key=rank)
    return best.state, best.evaluation, stats
