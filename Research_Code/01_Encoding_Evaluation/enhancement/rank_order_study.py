"""Execution core for the frozen 2026-09-26 rank-order follow-up study.

The module is separate from the frozen v2 source.  It supplies the prospective
random streams, scrambled scalar mapping, and configuration overrides required
by ENHANCEMENT_RANK_ORDER_20260926_FROZEN.md.
"""

from __future__ import annotations

from math import perm, sqrt
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from encoding_eval.encodings import (
    ObjectRelabeling,
    dissertation_rank,
    dissertation_unrank,
    lexicographic_rank,
    lexicographic_unrank,
    random_keys_decode,
)
from encoding_eval.experiments import Instance
from encoding_eval.v2_optimizers import (
    _Tracker,
    _apply_move,
    _key_vector,
    _moves,
    reflect_unit,
)


STUDY_NAMESPACE = 20260926
N, K, M = 12, 6, perm(12, 6)
TRAIN_IDS = tuple(range(260_926_001, 260_926_007))
EVAL_IDS = tuple(range(260_926_101, 260_926_113))
TRAIN_SEEDS = (0, 1, 2)
EVAL_SEEDS = tuple(range(10))
ENCODINGS = ("block", "lex", "key", "scramble")
OPTIMIZERS = ("cma", "de", "pso")
ENCODING_ID = {name: index + 1 for index, name in enumerate(ENCODINGS)}
OPTIMIZER_ID = {name: index + 1 for index, name in enumerate(OPTIMIZERS)}
CHECKPOINTS = (1, 100, 500, 1000, 2000, 5000)
CANDIDATES = {
    "cma": (0.001, 0.01, 0.05, 0.15, 0.3),
    "de": (0.2, 0.4, 0.6, 0.8, 1.0),
    "pso": (4.05, 4.1, 4.2, 4.4, 5.0),
}
FIXED_INDEX = {"cma": 3, "de": 3, "pso": 1}


def seed_rng(component: int, stage: int, index: int, *parts: int
             ) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [STUDY_NAMESPACE, component, stage, index, *parts]))


def generate_scramble(stage: int, index: int) -> np.ndarray:
    return seed_rng(1101, stage, index).permutation(M).astype(np.uint32)


def generate_path_instance(stage: int, index: int, instance_id: int) -> Instance:
    rng = seed_rng(1102, stage, index)
    nodes = tuple(float(x) for x in rng.random(N))
    matrix = rng.random((N, N))
    np.fill_diagonal(matrix, 0.0)
    edges = tuple(tuple(float(x) for x in row) for row in matrix)
    return Instance("path", N, instance_id, nodes, edge_values=edges)


def initial_candidate(stage: int, index: int, seed: int) -> tuple[int, ...]:
    rng = seed_rng(1103, stage, index, seed)
    return tuple(int(x) for x in rng.choice(N, size=K, replace=False))


def optimizer_rng(stage: int, index: int, seed: int, optimizer: str,
                  encoding: str, configuration: int) -> np.random.Generator:
    return seed_rng(1104, stage, index, seed, OPTIMIZER_ID[optimizer],
                    ENCODING_ID[encoding], configuration)


def pso_parameters(phi: float) -> tuple[float, float, float]:
    if phi <= 4:
        raise ValueError("phi must exceed four")
    chi = 2.0 / (phi - 2.0 + sqrt(phi * phi - 4.0 * phi))
    return chi, phi / 2.0, phi / 2.0


def build_decoder(encoding: str, initial: tuple[int, ...],
                  rng: np.random.Generator, scramble: np.ndarray
                  ) -> tuple[np.ndarray, Callable[[np.ndarray], tuple[int, ...]], int]:
    if scramble.shape != (M,) or scramble.dtype.kind not in "ui":
        raise ValueError("scramble must be an integer permutation of range(M)")
    if encoding == "block":
        initial_rank = dissertation_rank(initial, N)
        decode_rank = lambda rank: dissertation_unrank(rank, N, K)
    elif encoding == "lex":
        initial_rank = lexicographic_rank(initial, N)
        decode_rank = lambda rank: lexicographic_unrank(rank, N, K)
    elif encoding == "scramble":
        inverse = np.empty(M, dtype=np.uint32)
        inverse[scramble] = np.arange(M, dtype=np.uint32)
        lex_rank = lexicographic_rank(initial, N)
        initial_rank = int(inverse[lex_rank])
        decode_rank = lambda rank: lexicographic_unrank(int(scramble[rank]), N, K)
    elif encoding == "key":
        genotype = _key_vector(initial, N, rng)
        return genotype, lambda x: random_keys_decode(x, K), N
    else:
        raise ValueError(f"unknown encoding {encoding!r}")

    genotype = np.array([float(initial_rank / (M - 1))])

    def decode(x: np.ndarray) -> tuple[int, ...]:
        scaled = float(M - 1) * float(x[0])
        if not np.isfinite(scaled):
            raise ValueError("non-finite scalar rank")
        rank = round(scaled)
        if not 0 <= rank < M:
            raise ValueError("scalar rank outside range")
        return decode_rank(rank)

    return genotype, decode, 1


def _initialize(encoding: str, optimizer: str, instance: Instance,
                initial: tuple[int, ...], budget: int, seed: int, stage: int,
                index: int, configuration: int, scramble: np.ndarray):
    rng = optimizer_rng(stage, index, seed, optimizer, encoding, configuration)
    genotype, decode, dimension = build_decoder(encoding, initial, rng, scramble)
    relabeling = ObjectRelabeling(tuple(range(N)))
    tracker = _Tracker(instance, relabeling, initial, budget, set(CHECKPOINTS))
    initial_fitness = tracker.propose(genotype, decode)
    return rng, genotype, decode, dimension, tracker, initial_fitness, tracker.final_old


def run_cma(encoding: str, instance: Instance, initial: tuple[int, ...],
            budget: int, seed: int, stage: int, index: int, configuration: int,
            scramble: np.ndarray, sigma: float) -> tuple[dict, list[dict]]:
    import cma
    started = perf_counter()
    rng, genotype, decode, dimension, tracker, _fit, initial_decoded = _initialize(
        encoding, "cma", instance, initial, budget, seed, stage, index,
        configuration, scramble)
    restarts = 0
    repairs = 0
    termination = []

    def new_es(center):
        return cma.CMAEvolutionStrategy(np.asarray(center, dtype=float), sigma, {
            "seed": int(rng.integers(1, 2**31 - 1)), "popsize": 40,
            "verbose": -9, "verb_disp": 0, "verb_log": 0,
        })

    es = new_es(genotype)
    while tracker.proposals < budget:
        stop = dict(es.stop())
        if stop:
            termination.append({"proposal": tracker.proposals, "criteria": stop})
            restarts += 1
            es = new_es(rng.random(dimension))
        remaining = budget - tracker.proposals
        count = min(40, remaining)
        full = [np.asarray(x, dtype=float) for x in es.ask(40)]
        points = full[:count]
        tracker.unscored_optimizer_draws += 40 - count
        values = []
        for raw in points:
            repaired = bool(np.any((raw < 0) | (raw > 1)))
            repairs += repaired
            tracker.boundary_repaired_proposals += repaired
            values.append(tracker.propose(reflect_unit(raw), decode))
        if count == 40:
            es.tell(points, values)
    params = {"variant": "enhancement CMA-ES", "population_size": 40,
              "sigma0": sigma, "restart_count": restarts,
              "termination_details": termination, "configuration": configuration}
    return tracker.result(f"{encoding}_cma", dimension, started, initial_decoded,
                          repairs, params), tracker.trace


def run_de(encoding: str, instance: Instance, initial: tuple[int, ...],
           budget: int, seed: int, stage: int, index: int, configuration: int,
           scramble: np.ndarray, differential_weight: float
           ) -> tuple[dict, list[dict]]:
    started = perf_counter()
    rng, genotype, decode, dimension, tracker, initial_fit, initial_decoded = _initialize(
        encoding, "de", instance, initial, budget, seed, stage, index,
        configuration, scramble)
    population = np.empty((40, dimension))
    population[0] = genotype
    population[1:] = rng.random((39, dimension))
    fitness = np.full(40, np.inf); fitness[0] = initial_fit
    active = 1
    while active < 40 and tracker.proposals < budget:
        fitness[active] = tracker.propose(population[active], decode); active += 1
    repairs = 0
    while tracker.proposals < budget:
        for target in range(active):
            if tracker.proposals >= budget:
                break
            choices = np.delete(np.arange(active), target)
            a, b, c = rng.choice(choices, 3, replace=False)
            mutant = population[a] + differential_weight * (population[b] - population[c])
            cross = rng.random(dimension) < 0.9
            cross[int(rng.integers(dimension))] = True
            raw = np.where(cross, mutant, population[target])
            repaired = bool(np.any((raw < 0) | (raw > 1)))
            repairs += repaired; tracker.boundary_repaired_proposals += repaired
            trial = reflect_unit(raw)
            value = tracker.propose(trial, decode)
            if value <= fitness[target]:
                population[target], fitness[target] = trial, value
    params = {"variant": "DE/rand/1/bin", "population_size": 40,
              "F": differential_weight, "CR": 0.9, "configuration": configuration}
    return tracker.result(f"{encoding}_de", dimension, started, initial_decoded,
                          repairs, params), tracker.trace


def run_pso(encoding: str, instance: Instance, initial: tuple[int, ...],
            budget: int, seed: int, stage: int, index: int, configuration: int,
            scramble: np.ndarray, phi: float) -> tuple[dict, list[dict]]:
    started = perf_counter()
    rng, genotype, decode, dimension, tracker, initial_fit, initial_decoded = _initialize(
        encoding, "pso", instance, initial, budget, seed, stage, index,
        configuration, scramble)
    chi, c1, c2 = pso_parameters(phi)
    positions = rng.random((40, dimension)); positions[0] = genotype
    velocities = rng.uniform(-0.1, 0.1, (40, dimension))
    pbest = positions.copy(); pfitness = np.full(40, np.inf); pfitness[0] = initial_fit
    active = 1
    while active < 40 and tracker.proposals < budget:
        pfitness[active] = tracker.propose(positions[active], decode); active += 1
    gbest = pbest[int(np.argmin(pfitness[:active]))].copy()
    repairs = 0
    while tracker.proposals < budget:
        for particle in range(active):
            if tracker.proposals >= budget:
                break
            r1, r2 = rng.random(dimension), rng.random(dimension)
            velocities[particle] = chi * (
                velocities[particle] + c1 * r1 * (pbest[particle] - positions[particle])
                + c2 * r2 * (gbest - positions[particle]))
            raw = positions[particle] + velocities[particle]
            repaired_mask = (raw < 0) | (raw > 1)
            repaired = bool(np.any(repaired_mask))
            repairs += repaired; tracker.boundary_repaired_proposals += repaired
            z = np.mod(raw, 2.0)
            derivative = np.where(z <= 1, 1.0, -1.0)
            positions[particle] = np.where(z <= 1, z, 2.0 - z)
            velocities[particle] *= derivative
            value = tracker.propose(positions[particle], decode)
            if value <= pfitness[particle]:
                pbest[particle], pfitness[particle] = positions[particle], value
                if value <= np.min(pfitness[:active]):
                    gbest = positions[particle].copy()
    params = {"variant": "constricted global-best PSO", "swarm_size": 40,
              "phi": phi, "chi": chi, "c1": c1, "c2": c2,
              "initial_velocity_range": [-0.1, 0.1], "configuration": configuration}
    return tracker.result(f"{encoding}_pso", dimension, started, initial_decoded,
                          repairs, params), tracker.trace


def run_continuous(optimizer: str, encoding: str, configuration: int,
                   instance: Instance, initial: tuple[int, ...], budget: int,
                   seed: int, stage: int, index: int, scramble: np.ndarray):
    value = CANDIDATES[optimizer][configuration]
    if optimizer == "cma":
        return run_cma(encoding, instance, initial, budget, seed, stage, index,
                       configuration, scramble, value)
    if optimizer == "de":
        return run_de(encoding, instance, initial, budget, seed, stage, index,
                      configuration, scramble, value)
    if optimizer == "pso":
        return run_pso(encoding, instance, initial, budget, seed, stage, index,
                       configuration, scramble, value)
    raise ValueError(optimizer)


def run_ils(instance: Instance, initial: tuple[int, ...], budget: int, seed: int,
            stage: int, index: int) -> tuple[dict, list[dict]]:
    started = perf_counter()
    rng = seed_rng(1104, stage, index, seed, 4, 0, 0)
    relabeling = ObjectRelabeling(tuple(range(N)))
    tracker = _Tracker(instance, relabeling, initial, budget, set(CHECKPOINTS))
    current = initial
    current_value = tracker.evaluate_new(current)
    local_optima = perturbations = 0
    strength = max(2, int(round(0.1 * K)))
    while tracker.proposals < budget:
        moves = _moves(current, N)
        rng.shuffle(moves)
        improved = False
        for move in moves:
            if tracker.proposals >= budget:
                break
            proposal = _apply_move(current, move, N)
            value = tracker.evaluate_new(proposal)
            if value < current_value:
                current, current_value, improved = proposal, value, True
                break
        if tracker.proposals >= budget:
            break
        if improved:
            continue
        local_optima += 1
        perturbed = current
        for _ in range(strength):
            available = _moves(perturbed, N)
            perturbed = _apply_move(
                perturbed, available[int(rng.integers(len(available)))], N)
        current = perturbed
        current_value = tracker.evaluate_new(current)
        perturbations += 1
    params = {"variant": "v2 ILS with enhancement stream", "configuration": 0,
              "neighborhoods": ["swap", "insert", "reverse", "replace"],
              "perturbation_strength": strength, "local_optima_reached": local_optima,
              "perturbations": perturbations}
    return tracker.result("ils", K, started, initial, 0, params,
                          boundary_policy="not_applicable"), tracker.trace


def load_scramble(path: Path) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    if values.shape != (M,) or values.dtype != np.uint32:
        raise ValueError(f"invalid scramble array {path}")
    return values
