"""Synthetic instances and optimization methods from archived PILOT_V1."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import comb, hypot as math_hypot, perm, sqrt as math_sqrt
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


BASE_NAMESPACE = 0xA01E2026
FAMILY_ID = {"subset": 1, "order": 2, "path": 3, "ktsp": 4}
METHOD_ID = {"block_cma": 1, "lex_cma": 2, "key_cma": 3,
             "direct": 4, "uniform": 5}


def seeded_rng(*parts: int) -> np.random.Generator:
    """Create an independent deterministic generator from an integer namespace."""
    return np.random.default_rng(np.random.SeedSequence([BASE_NAMESPACE, *parts]))


@dataclass(frozen=True)
class Instance:
    family: str
    n: int
    instance_id: int
    node_values: tuple[float, ...] | None = None
    latent_order: tuple[int, ...] | None = None
    edge_values: tuple[tuple[float, ...], ...] | None = None
    coordinates: tuple[tuple[float, float], ...] | None = None

    def objective(self, candidate: Sequence[int]) -> float:
        k = len(candidate)
        if self.family == "subset":
            assert self.node_values is not None
            return sum(self.node_values[i] for i in candidate) / k
        if self.family == "order":
            if k == 1:
                return 0.0
            assert self.latent_order is not None
            positions = [0] * self.n
            for position, item in enumerate(self.latent_order):
                positions[item] = position
            inversions = sum(
                positions[candidate[i]] > positions[candidate[j]]
                for i in range(k) for j in range(i + 1, k)
            )
            return inversions / comb(k, 2)
        if self.family == "path":
            assert self.node_values is not None and self.edge_values is not None
            if k == 1:
                return self.node_values[candidate[0]]
            node = 0.5 * sum(self.node_values[i] for i in candidate) / k
            edge = 0.5 * sum(
                self.edge_values[candidate[i]][candidate[i + 1]]
                for i in range(k - 1)
            ) / (k - 1)
            return node + edge
        if self.family == "ktsp":
            if k < 1:
                raise ValueError("candidate must not be empty")
            assert self.edge_values is not None and self.coordinates is not None
            depot_distances = [math_hypot(x - 0.5, y - 0.5) for x, y in self.coordinates]
            raw = depot_distances[candidate[0]] + depot_distances[candidate[-1]]
            raw += sum(self.edge_values[candidate[i]][candidate[i + 1]]
                       for i in range(k - 1))
            return raw / ((k + 1) * math_sqrt(2.0))
        raise ValueError(f"unknown family {self.family!r}")

    def relabeled(self, relabeling: ObjectRelabeling) -> "Instance":
        if len(relabeling.new_to_old) != self.n:
            raise ValueError("relabeling dimension does not match instance")
        node = None if self.node_values is None else relabeling.data_to_new(self.node_values)
        latent = None
        if self.latent_order is not None:
            inverse = relabeling.old_to_new
            latent = tuple(inverse[old_id] for old_id in self.latent_order)
        edges = None
        if self.edge_values is not None:
            edges = tuple(
                tuple(self.edge_values[old_i][old_j] for old_j in relabeling.new_to_old)
                for old_i in relabeling.new_to_old
            )
        coordinates = (None if self.coordinates is None else
                       tuple(self.coordinates[old_id] for old_id in relabeling.new_to_old))
        return Instance(self.family, self.n, self.instance_id, node, latent, edges, coordinates)

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "n": self.n,
            "instance_id": self.instance_id,
            "seed_entropy": [BASE_NAMESPACE, FAMILY_ID[self.family], self.n, self.instance_id],
            "node_values": self.node_values,
            "latent_order": self.latent_order,
            "edge_values": self.edge_values,
            "coordinates": self.coordinates,
        }


def generate_instance(family: str, n: int, instance_id: int) -> Instance:
    rng = seeded_rng(FAMILY_ID[family], n, instance_id)
    if family == "subset":
        return Instance(family, n, instance_id, tuple(float(x) for x in rng.random(n)))
    if family == "order":
        return Instance(family, n, instance_id,
                        latent_order=tuple(int(x) for x in rng.permutation(n)))
    if family == "path":
        nodes = tuple(float(x) for x in rng.random(n))
        matrix = rng.random((n, n))
        np.fill_diagonal(matrix, 0.0)
        edges = tuple(tuple(float(x) for x in row) for row in matrix)
        return Instance(family, n, instance_id, nodes, edge_values=edges)
    if family == "ktsp":
        coordinates = tuple((float(x), float(y)) for x, y in rng.random((n, 2)))
        distances = tuple(
            tuple(math_hypot(coordinates[i][0] - coordinates[j][0],
                             coordinates[i][1] - coordinates[j][1]) for j in range(n))
            for i in range(n)
        )
        return Instance(family, n, instance_id, edge_values=distances,
                        coordinates=coordinates)
    raise ValueError(f"unknown family {family!r}")


def exact_optimum(instance: Instance, k: int) -> tuple[float, tuple[int, ...]]:
    if instance.family == "subset":
        assert instance.node_values is not None
        witness = tuple(sorted(range(instance.n), key=instance.node_values.__getitem__)[:k])
        return instance.objective(witness), witness
    if instance.family == "order":
        assert instance.latent_order is not None
        witness = instance.latent_order[:k]
        return 0.0, witness
    if instance.family == "path":
        return exact_path_optimum(instance, k)
    if instance.family == "ktsp":
        return exact_ktsp_optimum(instance, k)
    raise ValueError(f"unknown family {instance.family!r}")


def raw_ktsp_length(instance: Instance, candidate: Sequence[int]) -> float:
    if instance.family != "ktsp":
        raise ValueError("raw tour length requires a ktsp instance")
    assert instance.edge_values is not None and instance.coordinates is not None
    depot = [math_hypot(x - 0.5, y - 0.5) for x, y in instance.coordinates]
    return (depot[candidate[0]] +
            sum(instance.edge_values[candidate[i]][candidate[i + 1]]
                for i in range(len(candidate) - 1)) +
            depot[candidate[-1]])


def exact_ktsp_optimum(instance: Instance, k: int) -> tuple[float, tuple[int, ...]]:
    """Subset-and-last-object dynamic program for a rooted exact-k tour."""
    if instance.family != "ktsp":
        raise ValueError("tour dynamic program requires a ktsp instance")
    assert instance.edge_values is not None and instance.coordinates is not None
    n = instance.n
    depot = [math_hypot(x - 0.5, y - 0.5) for x, y in instance.coordinates]
    current: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {
        (1 << i, i): (depot[i], (i,)) for i in range(n)
    }
    for _size in range(2, k + 1):
        nxt: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (mask, last), (cost, path) in current.items():
            for item in range(n):
                if mask & (1 << item):
                    continue
                key = (mask | (1 << item), item)
                proposal = (cost + instance.edge_values[last][item], path + (item,))
                previous = nxt.get(key)
                if previous is None or proposal < previous:
                    nxt[key] = proposal
        current = nxt
    raw, witness = min((cost + depot[last], path)
                       for (_mask, last), (cost, path) in current.items())
    return raw / ((k + 1) * math_sqrt(2.0)), witness


def exact_path_optimum(instance: Instance, k: int) -> tuple[float, tuple[int, ...]]:
    """Subset-and-last-object dynamic program for the normalized open path."""
    if instance.family != "path":
        raise ValueError("path dynamic program requires a path instance")
    assert instance.node_values is not None and instance.edge_values is not None
    n = instance.n
    node_scale = 1.0 if k == 1 else 0.5 / k
    edge_scale = 0.0 if k == 1 else 0.5 / (k - 1)
    current: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {
        (1 << i, i): (node_scale * instance.node_values[i], (i,)) for i in range(n)
    }
    if k == 1:
        return min(current.values(), key=lambda item: (item[0], item[1]))
    for _size in range(2, k + 1):
        nxt: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (mask, last), (cost, path) in current.items():
            for item in range(n):
                if mask & (1 << item):
                    continue
                new_mask = mask | (1 << item)
                new_cost = (cost + node_scale * instance.node_values[item]
                            + edge_scale * instance.edge_values[last][item])
                key = (new_mask, item)
                proposal = (new_cost, path + (item,))
                previous = nxt.get(key)
                if previous is None or proposal < previous:
                    nxt[key] = proposal
        current = nxt
    return min(current.values(), key=lambda item: (item[0], item[1]))


def enumeration_path_optimum(instance: Instance, k: int) -> tuple[float, tuple[int, ...]]:
    return min((instance.objective(candidate), candidate)
               for candidate in permutations(range(instance.n), k))


def make_relabeling(family: str, n: int, instance_id: int, label_id: int) -> ObjectRelabeling:
    if label_id == 0:
        return ObjectRelabeling(tuple(range(n)))
    rng = seeded_rng(20, FAMILY_ID[family], n, instance_id, label_id)
    return ObjectRelabeling(tuple(int(x) for x in rng.permutation(n)))


def initial_physical_candidate(family: str, n: int, k: int,
                               instance_id: int, seed: int) -> tuple[int, ...]:
    rng = seeded_rng(30, FAMILY_ID[family], n, k, instance_id, seed)
    return tuple(int(x) for x in rng.choice(n, size=k, replace=False))


def run_rng(method: str, family: str, n: int, k: int, instance_id: int,
            seed: int, label_id: int, sigma_code: int = 0) -> np.random.Generator:
    return seeded_rng(40, METHOD_ID[method], FAMILY_ID[family], n, k,
                      instance_id, seed, label_id, sigma_code)


def _trace_if_due(trace: list[dict], trace_calls: set[int], calls: int,
                  best_value: float, sigma: float | None, restarts: int) -> None:
    if calls in trace_calls:
        trace.append({"calls": calls, "best_value": best_value,
                      "effective_sigma": sigma, "restarts": restarts})


def run_cma(
    method: str,
    instance: Instance,
    k: int,
    relabeling: ObjectRelabeling,
    initial_old: tuple[int, ...],
    sigma0: float,
    budget: int,
    seed: int,
    label_id: int,
    trace_points: Sequence[int],
    boundary_policy: str = "rejection",
) -> tuple[dict, list[dict]]:
    import cma

    started = perf_counter()
    n = instance.n
    relabeled_instance = instance.relabeled(relabeling)
    initial_new = relabeling.candidate_to_new(initial_old)
    total = perm(n, k)
    decoder_seconds = 0.0

    if method == "block_cma":
        dimension = 1
        initial_rank = dissertation_rank(initial_new, n)
        mean = np.array([initial_rank / (total - 1)], dtype=float)

        def decode(x):
            rank = round((total - 1) * float(x[0]))
            return dissertation_unrank(rank, n, k)
    elif method == "lex_cma":
        dimension = 1
        initial_rank = lexicographic_rank(initial_new, n)
        mean = np.array([initial_rank / (total - 1)], dtype=float)

        def decode(x):
            rank = round((total - 1) * float(x[0]))
            return lexicographic_unrank(rank, n, k)
    elif method == "key_cma":
        dimension = n
        rng_init = run_rng(method, instance.family, n, k, instance.instance_id,
                           seed, label_id, 901)
        unused = [i for i in range(n) if i not in initial_new]
        rng_init.shuffle(unused)
        complete_order = initial_new + tuple(unused)
        mean = np.empty(n, dtype=float)
        spaced = np.linspace(0.0, 1.0, n)
        for position, item in enumerate(complete_order):
            mean[item] = spaced[position]

        def decode(x):
            return random_keys_decode(x, k)
    else:
        raise ValueError(f"not a CMA method: {method}")

    rng = run_rng(method, instance.family, n, k, instance.instance_id,
                  seed, label_id, int(round(sigma0 * 1000)))
    cma_seed = int(rng.integers(1, 2**31 - 1))
    opts = {"seed": cma_seed, "popsize": 8, "verbose": -9,
            "verb_disp": 0, "verb_log": 0}

    def new_es(center):
        return cma.CMAEvolutionStrategy(np.asarray(center, dtype=float), sigma0, opts)

    es = new_es(mean)
    attempted = 1
    rejected = 0
    calls = 0
    failure = ""
    restarts = 0
    termination_details: list[dict] = []
    unique_tuples: set[tuple[int, ...]] = set()
    unique_subsets: set[frozenset[int]] = set()
    trace: list[dict] = []
    trace_calls = set(trace_points)
    best_value = float("inf")
    best_old: tuple[int, ...] | None = None
    final_old: tuple[int, ...] | None = None

    decode_start = perf_counter()
    decoded_mean = decode(mean)
    decoder_seconds += perf_counter() - decode_start
    float_initial_changed = relabeling.candidate_to_old(decoded_mean) != initial_old

    def evaluate(new_candidate: tuple[int, ...], sigma: float | None) -> float:
        nonlocal calls, best_value, best_old, final_old
        value = relabeled_instance.objective(new_candidate)
        old_candidate = relabeling.candidate_to_old(new_candidate)
        calls += 1
        final_old = old_candidate
        unique_tuples.add(old_candidate)
        unique_subsets.add(frozenset(old_candidate))
        if value < best_value:
            best_value = value
            best_old = old_candidate
        _trace_if_due(trace, trace_calls, calls, best_value, sigma, restarts)
        return value

    evaluate(decoded_mean, es.sigma)

    while calls < budget and not failure:
        stop = dict(es.stop())
        if stop:
            termination_details.append({"call": calls, "criteria": stop})
            restarts += 1
            restart_center = rng.random(dimension)
            attempted += 1
            decode_start = perf_counter()
            restart_candidate = decode(restart_center)
            decoder_seconds += perf_counter() - decode_start
            evaluate(restart_candidate, sigma0)
            if calls >= budget:
                break
            cma_seed = int(rng.integers(1, 2**31 - 1))
            opts["seed"] = cma_seed
            es = new_es(restart_center)
            continue

        batch_size = min(8, budget - calls)
        xs: list[np.ndarray] = []
        candidates: list[tuple[int, ...]] = []
        values: list[float] = []
        for _ in range(batch_size):
            accepted = False
            for _attempt in range(10_000):
                x = np.asarray(es.ask(1)[0], dtype=float)
                attempted += 1
                if boundary_policy == "reflection" or np.all((0.0 <= x) & (x <= 1.0)):
                    accepted = True
                    break
                rejected += 1
            if not accepted:
                failure = "rejection_limit_exceeded"
                break
            decoded_x = x
            if boundary_policy == "reflection":
                z = np.mod(x, 2.0)
                decoded_x = np.where(z <= 1.0, z, 2.0 - z)
            elif boundary_policy != "rejection":
                raise ValueError(f"unknown boundary policy {boundary_policy!r}")
            decode_start = perf_counter()
            candidate = decode(decoded_x)
            decoder_seconds += perf_counter() - decode_start
            xs.append(x)
            candidates.append(candidate)
            values.append(evaluate(candidate, es.sigma))
        if failure:
            break
        if len(xs) == 8:
            es.tell(xs, values)

    assert best_old is not None and final_old is not None
    result = {
        "method": method,
        "dimension": dimension,
        "sigma0": sigma0,
        "cma_population": 8,
        "initial_physical_tuple": initial_old,
        "final_physical_tuple": final_old,
        "best_physical_tuple": best_old,
        "best_value": best_value,
        "attempted_draws": attempted,
        "rejected_draws": rejected,
        "objective_calls": calls,
        "unique_tuples": len(unique_tuples),
        "unique_subsets": len(unique_subsets),
        "decoder_seconds": decoder_seconds,
        "wall_seconds": perf_counter() - started,
        "restart_count": restarts,
        "termination_details": termination_details,
        "failure_status": failure,
        "float_initial_changed": float_initial_changed,
        "boundary_policy": boundary_policy,
    }
    return result, trace


def run_direct(instance: Instance, k: int, relabeling: ObjectRelabeling,
               initial_old: tuple[int, ...], budget: int, seed: int,
               label_id: int, trace_points: Sequence[int]) -> tuple[dict, list[dict]]:
    started = perf_counter()
    n = instance.n
    relabeled_instance = instance.relabeled(relabeling)
    current = relabeling.candidate_to_new(initial_old)
    rng = run_rng("direct", instance.family, n, k, instance.instance_id, seed, label_id)
    current_value = relabeled_instance.objective(current)
    best_value = current_value
    best = current
    final_evaluated = current
    unique_tuples = {initial_old}
    unique_subsets = {frozenset(initial_old)}
    trace: list[dict] = []
    trace_calls = set(trace_points)
    _trace_if_due(trace, trace_calls, 1, best_value, None, 0)
    calls = 1
    while calls < budget:
        moves = []
        if k >= 2:
            moves.extend(("swap", "insert"))
        if k < n:
            moves.append("replace")
        if not moves:
            # The only feasible state for n=k=1 is deliberately reevaluated.
            calls += 1
            _trace_if_due(trace, trace_calls, calls, best_value, None, 0)
            continue
        move = moves[int(rng.integers(len(moves)))]
        proposal = list(current)
        if move == "swap":
            i, j = (int(x) for x in rng.choice(k, size=2, replace=False))
            proposal[i], proposal[j] = proposal[j], proposal[i]
        elif move == "insert":
            i, j = (int(x) for x in rng.choice(k, size=2, replace=False))
            item = proposal.pop(i)
            proposal.insert(j, item)
        else:
            position = int(rng.integers(k))
            unused = [x for x in range(n) if x not in current]
            proposal[position] = unused[int(rng.integers(len(unused)))]
        proposal_tuple = tuple(proposal)
        value = relabeled_instance.objective(proposal_tuple)
        calls += 1
        final_evaluated = proposal_tuple
        old_proposal = relabeling.candidate_to_old(proposal_tuple)
        unique_tuples.add(old_proposal)
        unique_subsets.add(frozenset(old_proposal))
        if value <= current_value:
            current, current_value = proposal_tuple, value
        if value < best_value:
            best, best_value = proposal_tuple, value
        _trace_if_due(trace, trace_calls, calls, best_value, None, 0)
    result = {
        "method": "direct", "dimension": k, "sigma0": None,
        "cma_population": None, "initial_physical_tuple": initial_old,
        "final_physical_tuple": relabeling.candidate_to_old(final_evaluated),
        "best_physical_tuple": relabeling.candidate_to_old(best),
        "best_value": best_value, "attempted_draws": calls,
        "rejected_draws": 0, "objective_calls": calls,
        "unique_tuples": len(unique_tuples), "unique_subsets": len(unique_subsets),
        "decoder_seconds": 0.0, "wall_seconds": perf_counter() - started,
        "restart_count": 0, "termination_details": [], "failure_status": "",
        "float_initial_changed": False,
    }
    return result, trace


def run_uniform(instance: Instance, k: int, relabeling: ObjectRelabeling,
                initial_old: tuple[int, ...], budget: int, seed: int,
                label_id: int, trace_points: Sequence[int]) -> tuple[dict, list[dict]]:
    started = perf_counter()
    n = instance.n
    relabeled_instance = instance.relabeled(relabeling)
    rng = run_rng("uniform", instance.family, n, k, instance.instance_id, seed, label_id)
    initial_new = relabeling.candidate_to_new(initial_old)
    best = initial_new
    final = initial_new
    best_value = relabeled_instance.objective(initial_new)
    unique_tuples = {initial_old}
    unique_subsets = {frozenset(initial_old)}
    trace: list[dict] = []
    trace_calls = set(trace_points)
    _trace_if_due(trace, trace_calls, 1, best_value, None, 0)
    for calls in range(2, budget + 1):
        final = tuple(int(x) for x in rng.choice(n, size=k, replace=False))
        value = relabeled_instance.objective(final)
        old = relabeling.candidate_to_old(final)
        unique_tuples.add(old)
        unique_subsets.add(frozenset(old))
        if value < best_value:
            best, best_value = final, value
        _trace_if_due(trace, trace_calls, calls, best_value, None, 0)
    result = {
        "method": "uniform", "dimension": k, "sigma0": None,
        "cma_population": None, "initial_physical_tuple": initial_old,
        "final_physical_tuple": relabeling.candidate_to_old(final),
        "best_physical_tuple": relabeling.candidate_to_old(best),
        "best_value": best_value, "attempted_draws": budget,
        "rejected_draws": 0, "objective_calls": budget,
        "unique_tuples": len(unique_tuples), "unique_subsets": len(unique_subsets),
        "decoder_seconds": 0.0, "wall_seconds": perf_counter() - started,
        "restart_count": 0, "termination_details": [], "failure_status": "",
        "float_initial_changed": False,
    }
    return result, trace
