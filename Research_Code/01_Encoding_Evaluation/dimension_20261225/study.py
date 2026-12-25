from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

CODE_ROOT = Path(__file__).resolve().parents[1]
for path in (CODE_ROOT / "vendor", CODE_ROOT / "src", CODE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
from encoding_eval.encodings import (
    dissertation_rank, dissertation_unrank, lexicographic_rank,
    lexicographic_unrank, random_keys_decode,
)
from encoding_eval.experiments import Instance
from encoding_eval.v2_optimizers import _key_vector
from enhancement import rank_order_study as existing

NAMESPACE = 20261225
N, K, M = 12, 6, 665280
FACTORS_12 = (2, 2, 3, 11, 2, 5, 3, 3, 2, 2, 2, 7)
RADICES = {1: (M,), 6: (4, 33, 10, 9, 4, 14), 12: FACTORS_12}
PATH_IDS = tuple(range(261225001, 261225017))
REPETITIONS = tuple(range(4))
OPTIMIZERS = ("cma", "de", "pso")
CHECKPOINTS = (1, 100, 500, 1000, 2000, 5000)
BUDGET = 5000
TAGS = {"path": 101, "start": 102, "permutation": 103, "key_tail": 104, "optimizer": 105}
OPT_ID = {"cma": 1, "de": 2, "pso": 3}
FIXED_CONFIG = {"cma": 3, "de": 3, "pso": 1}
METHODS = (
    "block_grid_1", "block_grid_6", "block_grid_12",
    "lex_grid_1", "lex_grid_6", "lex_grid_12",
    "scramble_grid_1", "scramble_grid_6", "scramble_grid_12",
    "key_ordinary", "key_shuffled", "block_padded12", "lex_padded12",
    "block_historical", "lex_historical",
)


def rng_for(tag: str, path_id: int, repetition: int = 0, *extra: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [NAMESPACE, TAGS[tag], path_id, repetition, *extra]))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def generate_instance(path_id: int) -> Instance:
    rng = rng_for("path", path_id)
    nodes = tuple(float(x) for x in rng.random(N))
    matrix = rng.random((N, N)); np.fill_diagonal(matrix, 0.0)
    edges = tuple(tuple(float(x) for x in row) for row in matrix)
    return Instance("path", N, path_id, nodes, edge_values=edges)


def initial_tuple(path_id: int, repetition: int) -> tuple[int, ...]:
    rng = rng_for("start", path_id, repetition)
    return tuple(int(x) for x in rng.choice(N, size=K, replace=False))


def generate_permutation(path_id: int, repetition: int) -> np.ndarray:
    return rng_for("permutation", path_id, repetition).permutation(M).astype(np.uint32)


def ordinary_key_vector(initial: tuple[int, ...], path_id: int, repetition: int) -> np.ndarray:
    return _key_vector(initial, N, rng_for("key_tail", path_id, repetition))


def fixed_key_permutation(permutation: np.ndarray, start_lex_rank: int) -> np.ndarray:
    fixed = permutation.copy()
    preimage = int(np.flatnonzero(fixed == start_lex_rank)[0])
    fixed[start_lex_rank], fixed[preimage] = fixed[preimage], fixed[start_lex_rank]
    return fixed


def rank_to_digits(rank: int, radices: tuple[int, ...]) -> tuple[int, ...]:
    if math.prod(radices) != M or not 0 <= rank < M:
        raise ValueError("invalid mixed-radix rank or radices")
    digits = [0] * len(radices); remainder = int(rank)
    for i in range(len(radices) - 1, -1, -1):
        remainder, digits[i] = divmod(remainder, radices[i])
    if remainder:
        raise AssertionError("rank conversion left a remainder")
    return tuple(digits)


def digits_to_rank(digits: tuple[int, ...], radices: tuple[int, ...]) -> int:
    if len(digits) != len(radices):
        raise ValueError("digit/radix length mismatch")
    rank = 0
    for digit, radix in zip(digits, radices):
        if not 0 <= int(digit) < radix:
            raise ValueError("mixed-radix digit outside range")
        rank = rank * radix + int(digit)
    return rank


def grid_rank(values: np.ndarray, radices: tuple[int, ...]) -> int:
    if len(values) < len(radices):
        raise ValueError("not enough coordinates")
    digits = tuple(min(b - 1, math.floor(b * float(values[i]))) for i, b in enumerate(radices))
    return digits_to_rank(digits, radices)


def grid_start(rank: int, radices: tuple[int, ...], padded: bool = False) -> np.ndarray:
    digits = rank_to_digits(rank, radices)
    values = [(digit + .5) / radix for digit, radix in zip(digits, radices)]
    if padded:
        if len(radices) != 1:
            raise ValueError("only one-coordinate grids may be padded")
        values += [.5] * 11
    return np.asarray(values, dtype=float)


@dataclass(frozen=True)
class DecoderSpec:
    method: str
    dimension: int
    active_coordinates: int
    initial: np.ndarray
    decode: Callable[[np.ndarray], tuple[int, ...]]
    assignment: str
    historical: bool = False


def build_specs(initial: tuple[int, ...], permutation: np.ndarray,
                key_vector: np.ndarray) -> dict[str, DecoderSpec]:
    if permutation.shape != (M,) or not np.array_equal(np.sort(permutation), np.arange(M, dtype=np.uint32)):
        raise ValueError("invalid rank permutation")
    block_rank = dissertation_rank(initial, N); lex_rank = lexicographic_rank(initial, N)
    inverse = np.empty(M, dtype=np.uint32); inverse[permutation] = np.arange(M, dtype=np.uint32)
    scramble_input = int(inverse[lex_rank])
    fixed = fixed_key_permutation(permutation, lex_rank)
    specs: dict[str, DecoderSpec] = {}
    assignments = {
        "block": (block_rank, lambda r: dissertation_unrank(r, N, K)),
        "lex": (lex_rank, lambda r: lexicographic_unrank(r, N, K)),
        "scramble": (scramble_input, lambda r: lexicographic_unrank(int(permutation[r]), N, K)),
    }
    for assignment, (start_rank, unrank) in assignments.items():
        for dimension in (1, 6, 12):
            radices = RADICES[dimension]
            method = f"{assignment}_grid_{dimension}"
            specs[method] = DecoderSpec(
                method, dimension, dimension, grid_start(start_rank, radices),
                lambda x, radices=radices, unrank=unrank: unrank(grid_rank(x, radices)), assignment)
    specs["key_ordinary"] = DecoderSpec(
        "key_ordinary", 12, 12, key_vector.copy(), lambda x: random_keys_decode(x, K), "key")
    specs["key_shuffled"] = DecoderSpec(
        "key_shuffled", 12, 12, key_vector.copy(),
        lambda x: lexicographic_unrank(int(fixed[lexicographic_rank(random_keys_decode(x, K), N)]), N, K),
        "key_shuffled")
    historical_inputs = (
        ("block", block_rank, lambda r: dissertation_unrank(r, N, K)),
        ("lex", lex_rank, lambda r: lexicographic_unrank(r, N, K)),
    )
    for assignment, start_rank, unrank in historical_inputs:
        method = f"{assignment}_padded12"
        specs[method] = DecoderSpec(
            method, 12, 1, grid_start(start_rank, RADICES[1], padded=True),
            lambda x, unrank=unrank: unrank(grid_rank(x, RADICES[1])), f"{assignment}_padded")
    for assignment, start_rank, unrank in historical_inputs:
        method = f"{assignment}_historical"
        start = np.asarray([start_rank / (M - 1)], dtype=float)
        def historical_decode(x, unrank=unrank):
            rank = round((M - 1) * float(x[0]))
            if not 0 <= rank < M: raise ValueError("historical rank outside range")
            return unrank(rank)
        specs[method] = DecoderSpec(method, 1, 1, start, historical_decode,
                                    f"{assignment}_historical", True)
    if tuple(specs) != METHODS:
        raise AssertionError(f"method construction/order mismatch: {tuple(specs)}")
    return specs


def optimizer_rng(path_id: int, repetition: int, optimizer: str,
                  dimension: int) -> np.random.Generator:
    return rng_for("optimizer", path_id, repetition, OPT_ID[optimizer], dimension)


@contextmanager
def adapted_existing(spec: DecoderSpec, path_id: int, repetition: int, optimizer: str):
    old_build, old_rng = existing.build_decoder, existing.optimizer_rng
    def build_decoder(_encoding, _initial, _rng, _scramble):
        return spec.initial.copy(), spec.decode, spec.dimension
    def paired_rng(_stage, _index, _seed, _optimizer, _encoding, _configuration):
        return optimizer_rng(path_id, repetition, optimizer, spec.dimension)
    existing.build_decoder, existing.optimizer_rng = build_decoder, paired_rng
    try:
        yield
    finally:
        existing.build_decoder, existing.optimizer_rng = old_build, old_rng


def run_one(optimizer: str, spec: DecoderSpec, instance: Instance,
            initial: tuple[int, ...], path_id: int, repetition: int,
            permutation: np.ndarray, budget: int = BUDGET):
    with adapted_existing(spec, path_id, repetition, optimizer):
        config = FIXED_CONFIG[optimizer]
        if optimizer == "cma":
            result, trace = existing.run_cma(spec.method, instance, initial, budget,
                repetition, 2, path_id, config, permutation, sigma=.15)
        elif optimizer == "de":
            result, trace = existing.run_de(spec.method, instance, initial, budget,
                repetition, 2, path_id, config, permutation, differential_weight=.8)
        elif optimizer == "pso":
            result, trace = existing.run_pso(spec.method, instance, initial, budget,
                repetition, 2, path_id, config, permutation, phi=4.1)
        else:
            raise ValueError(optimizer)
    result.update({"optimizer": optimizer, "representation": spec.method,
                   "presented_dimension": spec.dimension,
                   "active_coordinates": spec.active_coordinates,
                   "assignment": spec.assignment, "historical_sensitivity": spec.historical,
                   "path_id": path_id, "repetition": repetition,
                   "run_id": f"{path_id}-{repetition}-{optimizer}-{spec.method}"})
    for row in trace:
        row.update({"optimizer": optimizer, "representation": spec.method,
                    "path_id": path_id, "repetition": repetition,
                    "run_id": result["run_id"]})
    return result, trace


def instance_to_npz(instance: Instance, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, node_values=np.asarray(instance.node_values, dtype=np.float64),
             edge_values=np.asarray(instance.edge_values, dtype=np.float64),
             path_id=np.asarray(instance.instance_id, dtype=np.int64))


def instance_from_npz(path: Path) -> Instance:
    with np.load(path, allow_pickle=False) as data:
        path_id = int(data["path_id"]); nodes = tuple(float(x) for x in data["node_values"])
        edges = tuple(tuple(float(x) for x in row) for row in data["edge_values"])
    return Instance("path", N, path_id, nodes, edge_values=edges)


def setup_assets(output_root: Path) -> dict:
    raw = output_root / "raw"; (raw / "instances").mkdir(parents=True, exist_ok=True)
    (raw / "maps").mkdir(parents=True, exist_ok=True)
    metadata = []; started_all = perf_counter()
    for path_id in PATH_IDS:
        instance = generate_instance(path_id); instance_path = raw / "instances" / f"path_{path_id}.npz"
        instance_to_npz(instance, instance_path)
        for repetition in REPETITIONS:
            started = perf_counter(); initial = initial_tuple(path_id, repetition)
            permutation = generate_permutation(path_id, repetition)
            map_path = raw / "maps" / f"permutation_{path_id}_{repetition}.npy"
            np.save(map_path, permutation, allow_pickle=False)
            key = ordinary_key_vector(initial, path_id, repetition)
            fixed = fixed_key_permutation(permutation, lexicographic_rank(initial, N))
            specs = build_specs(initial, permutation, key)
            if any(spec.decode(spec.initial) != initial for spec in specs.values()):
                raise RuntimeError("constructed start failed common physical coupling")
            metadata.append({"path_id": path_id, "repetition": repetition,
                "initial_tuple": initial, "path_seed_entropy": [NAMESPACE,TAGS["path"],path_id,0],
                "start_seed_entropy": [NAMESPACE,TAGS["start"],path_id,repetition],
                "permutation_seed_entropy": [NAMESPACE,TAGS["permutation"],path_id,repetition],
                "key_tail_seed_entropy": [NAMESPACE,TAGS["key_tail"],path_id,repetition],
                "instance_sha256": sha256(instance_path), "permutation_sha256": array_sha256(permutation),
                "key_fixed_permutation_sha256": array_sha256(fixed), "key_vector_sha256": array_sha256(key),
                "permutation_bytes": int(permutation.nbytes), "setup_seconds": perf_counter()-started})
    doc = {"created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
           "total_setup_seconds": perf_counter()-started_all, "records": metadata}
    (raw / "setup_metadata.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def load_assets(output_root: Path, path_id: int, repetition: int):
    instance = instance_from_npz(output_root / "raw" / "instances" / f"path_{path_id}.npz")
    permutation = np.load(output_root / "raw" / "maps" / f"permutation_{path_id}_{repetition}.npy", allow_pickle=False)
    initial = initial_tuple(path_id, repetition); key = ordinary_key_vector(initial, path_id, repetition)
    return instance, initial, permutation, key, build_specs(initial, permutation, key)


def shard_path(output_root: Path, path_id: int, repetition: int, optimizer: str) -> Path:
    return output_root / "raw" / "shards" / f"{path_id}_{repetition}_{optimizer}.json"


def run_shard(output_root: str, path_id: int, repetition: int, optimizer: str) -> dict:
    os.environ.update({"OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                       "VECLIB_MAXIMUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1"})
    root = Path(output_root); target = shard_path(root, path_id, repetition, optimizer)
    if target.exists():
        return {"status":"existing", "path":str(target), "path_id":path_id,
                "repetition":repetition, "optimizer":optimizer}
    instance, initial, permutation, _key, specs = load_assets(root, path_id, repetition)
    results=[]; traces=[]; started=perf_counter()
    for method in METHODS:
        result, trace = run_one(optimizer, specs[method], instance, initial,
                                path_id, repetition, permutation)
        results.append(result); traces.extend(trace)
    payload={"path_id":path_id,"repetition":repetition,"optimizer":optimizer,
             "elapsed_seconds":perf_counter()-started,"results":results,"traces":traces}
    target.parent.mkdir(parents=True,exist_ok=True); tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",",":"), allow_nan=False)+"\n"); tmp.replace(target)
    return {"status":"completed", "path":str(target), "path_id":path_id,
            "repetition":repetition, "optimizer":optimizer, "elapsed_seconds":payload["elapsed_seconds"]}
