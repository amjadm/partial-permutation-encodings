"""Budget-accounted optimizers for the separate Article 01 v2 extension.

This module does not alter the archived v1 runners. Continuous proposals use an
explicit periodic reflection map. Scalar decoding failures are retained as
invalid proposals and receive infinite optimizer fitness without an objective
call; they are never silently clamped to a valid rank.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import perm
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .encodings import (
    ObjectRelabeling,
    dissertation_rank,
    dissertation_unrank,
    lexicographic_rank,
    lexicographic_unrank,
    random_keys_decode,
)
from .experiments import FAMILY_ID, Instance, seeded_rng


V2_METHOD_ID = {
    "block_cma_v2": 91, "lex_cma_v2": 92, "key_cma_v2": 93,
    "block_de": 101, "lex_de": 102, "key_de": 103,
    "block_pso": 111, "lex_pso": 112, "key_pso": 113,
    "brkga": 121, "ils": 122,
}
V2_FAMILY_ID = {"path": 1, "tsplib": 2}


def reflect_unit(values: np.ndarray) -> np.ndarray:
    """Periodically reflect arbitrary finite values into the closed unit box."""
    z = np.mod(values, 2.0)
    return np.where(z <= 1.0, z, 2.0 - z)


def _rng(method: str, instance: Instance, k: int, seed: int,
         label_id: int) -> np.random.Generator:
    return seeded_rng(80, V2_METHOD_ID[method], V2_FAMILY_ID[instance.family],
                      instance.n, k, instance.instance_id, seed, label_id)


def _key_vector(candidate: tuple[int, ...], n: int,
                rng: np.random.Generator) -> np.ndarray:
    unused = [item for item in range(n) if item not in candidate]
    rng.shuffle(unused)
    order = candidate + tuple(unused)
    values = np.empty(n, dtype=float)
    for position, item in enumerate(order):
        values[item] = position / max(1, n - 1)
    return values


def _decoder(encoding: str, n: int, k: int,
             initial_new: tuple[int, ...], rng: np.random.Generator
             ) -> tuple[np.ndarray, Callable[[np.ndarray], tuple[int, ...]], int]:
    total = perm(n, k)
    if encoding == "block":
        initial_rank = dissertation_rank(initial_new, n)
        initial = np.array([0.0 if total == 1 else float(initial_rank / (total - 1))])

        def decode(x: np.ndarray) -> tuple[int, ...]:
            scaled = float(total - 1) * float(x[0])
            if not np.isfinite(scaled):
                raise ValueError("non-finite scalar rank")
            rank = round(scaled)
            if not 0 <= rank < total:
                raise ValueError(f"scalar rank {rank} outside [0,{total})")
            return dissertation_unrank(rank, n, k)
        return initial, decode, 1
    if encoding == "lex":
        initial_rank = lexicographic_rank(initial_new, n)
        initial = np.array([0.0 if total == 1 else float(initial_rank / (total - 1))])

        def decode(x: np.ndarray) -> tuple[int, ...]:
            scaled = float(total - 1) * float(x[0])
            if not np.isfinite(scaled):
                raise ValueError("non-finite scalar rank")
            rank = round(scaled)
            if not 0 <= rank < total:
                raise ValueError(f"scalar rank {rank} outside [0,{total})")
            return lexicographic_unrank(rank, n, k)
        return initial, decode, 1
    if encoding == "key":
        initial = _key_vector(initial_new, n, rng)
        return initial, lambda x: random_keys_decode(x, k), n
    raise ValueError(f"unknown encoding {encoding!r}")


@dataclass
class _Tracker:
    instance: Instance
    relabeling: ObjectRelabeling
    initial_old: tuple[int, ...]
    budget: int
    trace_points: set[int]
    proposals: int = 0
    objective_calls: int = 0
    invalid_decoder_proposals: int = 0
    duplicate_tuple_proposals: int = 0
    duplicate_subset_proposals: int = 0
    decoder_seconds: float = 0.0
    objective_seconds: float = 0.0
    boundary_repaired_proposals: int = 0
    unscored_optimizer_draws: int = 0
    started: float = field(default_factory=perf_counter)
    best_value: float = float("inf")
    best_old: tuple[int, ...] | None = None
    final_old: tuple[int, ...] | None = None
    seen_tuples: set[tuple[int, ...]] = field(default_factory=set)
    seen_subsets: set[frozenset[int]] = field(default_factory=set)
    trace: list[dict] = field(default_factory=list)

    def propose(self, genotype: np.ndarray,
                decode: Callable[[np.ndarray], tuple[int, ...]]) -> float:
        if self.proposals >= self.budget:
            raise RuntimeError("proposal budget exhausted")
        self.proposals += 1
        started = perf_counter()
        try:
            candidate = decode(genotype)
        except (ValueError, OverflowError):
            self.decoder_seconds += perf_counter() - started
            self.invalid_decoder_proposals += 1
            self._trace()
            return float("inf")
        self.decoder_seconds += perf_counter() - started
        old = self.relabeling.candidate_to_old(candidate)
        subset = frozenset(old)
        self.duplicate_tuple_proposals += old in self.seen_tuples
        self.duplicate_subset_proposals += subset in self.seen_subsets
        self.seen_tuples.add(old)
        self.seen_subsets.add(subset)
        started = perf_counter()
        value = self.instance.objective(old)
        self.objective_seconds += perf_counter() - started
        self.objective_calls += 1
        self.final_old = old
        if value < self.best_value:
            self.best_value, self.best_old = value, old
        self._trace()
        return value

    def evaluate_new(self, candidate: tuple[int, ...]) -> float:
        return self.propose(np.empty(0), lambda _x: candidate)

    def _trace(self) -> None:
        if self.proposals in self.trace_points:
            self.trace.append({
                "proposals": self.proposals,
                "valid_objective_calls": self.objective_calls,
                "best_value": self.best_value,
                "best_physical_tuple": self.best_old,
                "invalid_decoder_proposals": self.invalid_decoder_proposals,
                "unique_tuples": len(self.seen_tuples),
                "unique_subsets": len(self.seen_subsets),
                "duplicate_tuple_proposals": self.duplicate_tuple_proposals,
                "duplicate_subset_proposals": self.duplicate_subset_proposals,
                "boundary_repaired_proposals": self.boundary_repaired_proposals,
                "decoder_seconds": self.decoder_seconds,
                "objective_seconds": self.objective_seconds,
                "elapsed_seconds": perf_counter() - self.started,
            })

    def result(self, method: str, dimension: int, started: float,
               initial_decoded_old: tuple[int, ...] | None,
               boundary_repairs: int, parameters: dict,
               boundary_policy: str = "periodic_reflection") -> dict:
        return {
            "method": method,
            "dimension": dimension,
            "initial_physical_tuple": self.initial_old,
            "initial_decoded_physical_tuple": initial_decoded_old,
            "initial_decode_changed": initial_decoded_old != self.initial_old,
            "final_physical_tuple": self.final_old,
            "best_physical_tuple": self.best_old,
            "best_value": self.best_value,
            "proposal_budget": self.budget,
            "proposals": self.proposals,
            "valid_objective_calls": self.objective_calls,
            "invalid_decoder_proposals": self.invalid_decoder_proposals,
            "unique_tuples": len(self.seen_tuples),
            "unique_subsets": len(self.seen_subsets),
            "duplicate_tuple_proposals": self.duplicate_tuple_proposals,
            "duplicate_subset_proposals": self.duplicate_subset_proposals,
            "boundary_repaired_proposals": self.boundary_repaired_proposals,
            "unscored_optimizer_draws": self.unscored_optimizer_draws,
            "decoder_seconds": self.decoder_seconds,
            "objective_seconds": self.objective_seconds,
            "wall_seconds": perf_counter() - started,
            "failure_status": "" if self.best_old is not None else "no_valid_candidate",
            "boundary_policy": boundary_policy,
            "parameters": parameters,
        }


def _initialize_continuous(method: str, encoding: str, instance: Instance, k: int,
                           relabeling: ObjectRelabeling,
                           initial_old: tuple[int, ...], budget: int, seed: int,
                           label_id: int, trace_points: Sequence[int]):
    if budget < 1:
        raise ValueError("budget must be positive")
    rng = _rng(method, instance, k, seed, label_id)
    initial_new = relabeling.candidate_to_new(initial_old)
    initial, decode, dimension = _decoder(encoding, instance.n, k, initial_new, rng)
    tracker = _Tracker(instance, relabeling, initial_old, budget, set(trace_points))
    initial_fitness = tracker.propose(initial, decode)
    initial_decoded = tracker.final_old
    return rng, initial, decode, dimension, tracker, initial_fitness, initial_decoded


def run_de(encoding: str, instance: Instance, k: int,
           relabeling: ObjectRelabeling, initial_old: tuple[int, ...],
           budget: int, seed: int, label_id: int,
           trace_points: Sequence[int], population_size: int = 40,
           differential_weight: float = 0.8,
           crossover_probability: float = 0.9) -> tuple[dict, list[dict]]:
    """Run budget-matched DE/rand/1/bin with periodic reflection."""
    method = f"{encoding}_de"
    if population_size < 4:
        raise ValueError("DE population_size must be at least four")
    started = perf_counter()
    rng, initial, decode, dimension, tracker, initial_fit, initial_decoded = (
        _initialize_continuous(method, encoding, instance, k, relabeling,
                               initial_old, budget, seed, label_id, trace_points))
    population = np.empty((population_size, dimension), dtype=float)
    population[0] = initial
    population[1:] = rng.random((population_size - 1, dimension))
    fitness = np.full(population_size, float("inf"))
    fitness[0] = initial_fit
    active = 1
    while active < population_size and tracker.proposals < budget:
        fitness[active] = tracker.propose(population[active], decode)
        active += 1
    boundary_repairs = 0
    while tracker.proposals < budget and active >= 4:
        for target in range(active):
            if tracker.proposals >= budget:
                break
            choices = np.delete(np.arange(active), target)
            a, b, c = rng.choice(choices, 3, replace=False)
            mutant = population[a] + differential_weight * (population[b] - population[c])
            cross = rng.random(dimension) < crossover_probability
            cross[int(rng.integers(dimension))] = True
            raw_trial = np.where(cross, mutant, population[target])
            repaired = bool(np.any((raw_trial < 0.0) | (raw_trial > 1.0)))
            boundary_repairs += repaired
            tracker.boundary_repaired_proposals += repaired
            trial = reflect_unit(raw_trial)
            value = tracker.propose(trial, decode)
            if value <= fitness[target]:
                population[target], fitness[target] = trial, value
    parameters = {"variant": "DE/rand/1/bin", "population_size": population_size,
                  "F": differential_weight, "CR": crossover_probability}
    return (tracker.result(method, dimension, started, initial_decoded,
                           boundary_repairs, parameters), tracker.trace)


def run_cma_v2(encoding: str, instance: Instance, k: int,
               relabeling: ObjectRelabeling, initial_old: tuple[int, ...],
               budget: int, seed: int, label_id: int,
               trace_points: Sequence[int], sigma0: float,
               population_size: int = 40) -> tuple[dict, list[dict]]:
    """Run CMA-ES on the same reflected objective wrapper used by DE and PSO."""
    import cma

    rng_method = f"{encoding}_cma_v2"
    method = f"{encoding}_cma"
    if population_size < 2 or sigma0 <= 0:
        raise ValueError("CMA population and sigma must be positive")
    started = perf_counter()
    rng, initial, decode, dimension, tracker, _initial_fit, initial_decoded = (
        _initialize_continuous(rng_method, encoding, instance, k, relabeling,
                               initial_old, budget, seed, label_id, trace_points))
    restarts = 0
    boundary_repairs = 0
    termination_details: list[dict] = []

    def new_es(center: np.ndarray):
        options = {
            "seed": int(rng.integers(1, 2**31 - 1)), "popsize": population_size,
            "verbose": -9, "verb_disp": 0, "verb_log": 0,
        }
        return cma.CMAEvolutionStrategy(np.asarray(center, dtype=float), sigma0, options)

    es = new_es(initial)
    while tracker.proposals < budget:
        stop = dict(es.stop())
        if stop:
            termination_details.append({"proposal": tracker.proposals, "criteria": stop})
            restarts += 1
            es = new_es(rng.random(dimension))
        remaining = budget - tracker.proposals
        batch_size = min(population_size, remaining)
        full_raw_points = [np.asarray(x, dtype=float) for x in es.ask(population_size)]
        raw_points = full_raw_points[:batch_size]
        tracker.unscored_optimizer_draws += population_size - batch_size
        values: list[float] = []
        for raw in raw_points:
            repaired = bool(np.any((raw < 0.0) | (raw > 1.0)))
            boundary_repairs += repaired
            tracker.boundary_repaired_proposals += repaired
            values.append(tracker.propose(reflect_unit(raw), decode))
        if batch_size == population_size:
            es.tell(raw_points, values)
    parameters = {"variant": "CMA-ES on periodic reflected objective",
                  "sigma0": sigma0, "population_size": population_size,
                  "restart_count": restarts, "termination_details": termination_details}
    return (tracker.result(method, dimension, started, initial_decoded,
                           boundary_repairs, parameters), tracker.trace)


def run_pso(encoding: str, instance: Instance, k: int,
            relabeling: ObjectRelabeling, initial_old: tuple[int, ...],
            budget: int, seed: int, label_id: int,
            trace_points: Sequence[int], swarm_size: int = 40,
            constriction: float = 0.729843788,
            cognitive: float = 2.05, social: float = 2.05
            ) -> tuple[dict, list[dict]]:
    """Run canonical constricted global-best PSO with reflected positions."""
    method = f"{encoding}_pso"
    if swarm_size < 1:
        raise ValueError("swarm_size must be positive")
    started = perf_counter()
    rng, initial, decode, dimension, tracker, initial_fit, initial_decoded = (
        _initialize_continuous(method, encoding, instance, k, relabeling,
                               initial_old, budget, seed, label_id, trace_points))
    positions = rng.random((swarm_size, dimension))
    positions[0] = initial
    velocities = rng.uniform(-0.1, 0.1, (swarm_size, dimension))
    pbest = positions.copy()
    pfitness = np.full(swarm_size, float("inf"))
    pfitness[0] = initial_fit
    active = 1
    while active < swarm_size and tracker.proposals < budget:
        pfitness[active] = tracker.propose(positions[active], decode)
        active += 1
    gbest = pbest[int(np.argmin(pfitness[:active]))].copy()
    boundary_repairs = 0
    while tracker.proposals < budget:
        for particle in range(active):
            if tracker.proposals >= budget:
                break
            r1, r2 = rng.random(dimension), rng.random(dimension)
            velocities[particle] = constriction * (
                velocities[particle]
                + cognitive * r1 * (pbest[particle] - positions[particle])
                + social * r2 * (gbest - positions[particle]))
            raw = positions[particle] + velocities[particle]
            repaired_mask = (raw < 0.0) | (raw > 1.0)
            boundary_repairs += bool(np.any(repaired_mask))
            tracker.boundary_repaired_proposals += bool(np.any(repaired_mask))
            z = np.mod(raw, 2.0)
            derivative = np.where(z <= 1.0, 1.0, -1.0)
            positions[particle] = np.where(z <= 1.0, z, 2.0 - z)
            velocities[particle] *= derivative
            value = tracker.propose(positions[particle], decode)
            if value <= pfitness[particle]:
                pbest[particle], pfitness[particle] = positions[particle], value
                if value <= np.min(pfitness[:active]):
                    gbest = positions[particle].copy()
    parameters = {"variant": "global-best constricted PSO", "swarm_size": swarm_size,
                  "chi": constriction, "c1": cognitive, "c2": social,
                  "initial_velocity_range": [-0.1, 0.1]}
    return (tracker.result(method, dimension, started, initial_decoded,
                           boundary_repairs, parameters), tracker.trace)


def run_brkga(instance: Instance, k: int, relabeling: ObjectRelabeling,
              initial_old: tuple[int, ...], budget: int, seed: int,
              label_id: int, trace_points: Sequence[int], population_size: int = 100,
              elite_fraction: float = 0.20, mutant_fraction: float = 0.10,
              elite_allele_probability: float = 0.70) -> tuple[dict, list[dict]]:
    """Run a plain biased random-key genetic algorithm without local search."""
    method = "brkga"
    if population_size < 3 or not 0 < elite_fraction < 1 or not 0 <= mutant_fraction < 1:
        raise ValueError("invalid BRKGA population parameters")
    started = perf_counter()
    rng = _rng(method, instance, k, seed, label_id)
    initial_new = relabeling.candidate_to_new(initial_old)
    initial = _key_vector(initial_new, instance.n, rng)
    decode = lambda x: random_keys_decode(x, k)
    tracker = _Tracker(instance, relabeling, initial_old, budget, set(trace_points))
    population = rng.random((population_size, instance.n))
    population[0] = initial
    fitness = np.full(population_size, float("inf"))
    active = 0
    while active < population_size and tracker.proposals < budget:
        fitness[active] = tracker.propose(population[active], decode)
        active += 1
    initial_decoded = relabeling.candidate_to_old(decode(initial))
    elite_count = max(1, int(round(elite_fraction * population_size)))
    mutant_count = int(round(mutant_fraction * population_size))
    while tracker.proposals < budget and active >= 2:
        order = np.argsort(fitness[:active], kind="stable")
        elite_n = min(elite_count, active - 1)
        elites = population[order[:elite_n]].copy()
        nonelites = population[order[elite_n:active]].copy()
        next_population = [row.copy() for row in elites]
        next_fitness = [float(fitness[index]) for index in order[:elite_n]]
        offspring_target = population_size - elite_n
        generated = 0
        while generated < offspring_target and tracker.proposals < budget:
            if generated < mutant_count:
                child = rng.random(instance.n)
            else:
                elite_parent = elites[int(rng.integers(len(elites)))]
                other_parent = nonelites[int(rng.integers(len(nonelites)))]
                inherit_elite = rng.random(instance.n) < elite_allele_probability
                child = np.where(inherit_elite, elite_parent, other_parent)
            value = tracker.propose(child, decode)
            next_population.append(child)
            next_fitness.append(value)
            generated += 1
        population = np.asarray(next_population)
        fitness = np.asarray(next_fitness)
        active = len(population)
    parameters = {"variant": "plain BRKGA", "population_size": population_size,
                  "elite_fraction": elite_fraction, "mutant_fraction": mutant_fraction,
                  "elite_allele_probability": elite_allele_probability,
                  "local_search": False}
    return (tracker.result(method, instance.n, started, initial_decoded, 0, parameters,
                           boundary_policy="native_unit_random_keys"),
            tracker.trace)


def _apply_move(candidate: tuple[int, ...], move: tuple, n: int) -> tuple[int, ...]:
    proposal = list(candidate)
    kind = move[0]
    if kind == "swap":
        _, i, j = move
        proposal[i], proposal[j] = proposal[j], proposal[i]
    elif kind == "insert":
        _, i, j = move
        item = proposal.pop(i)
        proposal.insert(j, item)
    elif kind == "replace":
        _, position, item = move
        proposal[position] = item
    elif kind == "reverse":
        _, i, j = move
        proposal[i:j + 1] = reversed(proposal[i:j + 1])
    else:
        raise ValueError(f"unknown move {kind!r}")
    result = tuple(proposal)
    if len(result) != len(set(result)) or any(x < 0 or x >= n for x in result):
        raise AssertionError("move produced an infeasible tuple")
    return result


def _moves(candidate: tuple[int, ...], n: int) -> list[tuple]:
    k = len(candidate)
    moves: list[tuple] = []
    moves.extend(("swap", i, j) for i in range(k) for j in range(i + 1, k))
    moves.extend(("insert", i, j) for i in range(k) for j in range(k) if i != j)
    moves.extend(("reverse", i, j) for i in range(k) for j in range(i + 1, k))
    unused = [item for item in range(n) if item not in candidate]
    moves.extend(("replace", position, item) for position in range(k) for item in unused)
    return moves


def run_ils(instance: Instance, k: int, relabeling: ObjectRelabeling,
            initial_old: tuple[int, ...], budget: int, seed: int,
            label_id: int, trace_points: Sequence[int],
            perturbation_strength: int | None = None) -> tuple[dict, list[dict]]:
    """Run randomized first-improvement descent with iterated perturbations."""
    method = "ils"
    if budget < 1:
        raise ValueError("budget must be positive")
    started = perf_counter()
    rng = _rng(method, instance, k, seed, label_id)
    current = relabeling.candidate_to_new(initial_old)
    tracker = _Tracker(instance, relabeling, initial_old, budget, set(trace_points))
    current_value = tracker.evaluate_new(current)
    perturbation_strength = (max(2, int(round(0.1 * k)))
                             if perturbation_strength is None else perturbation_strength)
    local_optima = 0
    perturbations = 0
    while tracker.proposals < budget:
        moves = _moves(current, instance.n)
        if not moves:
            tracker.evaluate_new(current)
            continue
        rng.shuffle(moves)
        improved = False
        for move in moves:
            if tracker.proposals >= budget:
                break
            proposal = _apply_move(current, move, instance.n)
            value = tracker.evaluate_new(proposal)
            if value < current_value:
                current, current_value = proposal, value
                improved = True
                break
        if tracker.proposals >= budget:
            break
        if improved:
            continue
        local_optima += 1
        perturbed = current
        for _ in range(perturbation_strength):
            available = _moves(perturbed, instance.n)
            if not available:
                break
            perturbed = _apply_move(
                perturbed, available[int(rng.integers(len(available)))], instance.n)
        current = perturbed
        current_value = tracker.evaluate_new(current)
        perturbations += 1
    parameters = {"variant": "iterated randomized first-improvement local search",
                  "neighborhoods": ["swap", "insert", "reverse", "replace"],
                  "perturbation_strength": perturbation_strength,
                  "local_optima_reached": local_optima,
                  "perturbations": perturbations}
    return (tracker.result(method, k, started, initial_old, 0, parameters,
                           boundary_policy="not_applicable"), tracker.trace)
