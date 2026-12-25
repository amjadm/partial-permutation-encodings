#!/usr/bin/env python3
"""Execute the frozen Article 01 v2 main and predetermined long-budget arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import traceback
from importlib.metadata import version
from math import floor
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

from encoding_eval import ObjectRelabeling
from encoding_eval.experiments import BASE_NAMESPACE, exact_optimum
from encoding_eval.v2_benchmarks import SELECTED_TSPLIB, generate_v2_path, load_tsplib
from encoding_eval.v2_optimizers import run_brkga, run_cma_v2, run_de, run_ils, run_pso


METHODS = tuple(f"{encoding}_{algorithm}"
                for algorithm in ("cma", "de", "pso")
                for encoding in ("block", "lex", "key")) + ("brkga", "ils")
RATIOS = (0.25, 0.5, 1.0)
PATH_SIZES = (12, 20, 50, 100)
PATH_IDS = tuple(range(400, 412))
SEEDS = tuple(range(10))
LONG_NAMES = {"eil51", "rd100", "ch150"}
LONG_RATIOS = {0.5, 1.0}

_INSTANCES = {}
_SIGMAS = {}


def verify_manifest(path: Path, base: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        actual = hashlib.sha256((base / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"manifest mismatch: {relative}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded_k(n: int, ratio: float) -> int:
    return max(1, floor(ratio * n + 0.5))


def initial_candidate(family: str, n: int, k: int,
                      instance_id: int, seed: int) -> tuple[int, ...]:
    family_code = 1 if family == "path" else 2
    rng = np.random.default_rng(np.random.SeedSequence(
        [BASE_NAMESPACE, 210, family_code, n, k, instance_id, seed]))
    return tuple(int(x) for x in rng.choice(n, size=k, replace=False))


def _init_worker(instances, sigmas):
    global _INSTANCES, _SIGMAS
    _INSTANCES, _SIGMAS = instances, sigmas


def _run_task(task: dict) -> tuple[dict, list[dict]]:
    family, key, ratio, k, method, seed, budget = (
        task[name] for name in ("family", "instance_key", "ratio", "k", "method", "seed", "budget"))
    instance = _INSTANCES[key]
    initial = initial_candidate(family, instance.n, k, instance.instance_id, seed)
    relabeling = ObjectRelabeling(tuple(range(instance.n)))
    trace_points = (1, 100, 500, 1000, 2000, 5000)
    if budget == 20000:
        trace_points += (10000, 20000)
    try:
        if method.endswith("_cma"):
            encoding = method.split("_", 1)[0]
            result, trace = run_cma_v2(
                encoding, instance, k, relabeling, initial, budget, seed, 0,
                trace_points, sigma0=_SIGMAS[encoding], population_size=40)
        elif method.endswith("_de"):
            encoding = method.split("_", 1)[0]
            result, trace = run_de(
                encoding, instance, k, relabeling, initial, budget, seed, 0,
                trace_points, population_size=40)
        elif method.endswith("_pso"):
            encoding = method.split("_", 1)[0]
            result, trace = run_pso(
                encoding, instance, k, relabeling, initial, budget, seed, 0,
                trace_points, swarm_size=40)
        elif method == "brkga":
            result, trace = run_brkga(
                instance, k, relabeling, initial, budget, seed, 0,
                trace_points, population_size=100)
        else:
            result, trace = run_ils(
                instance, k, relabeling, initial, budget, seed, 0, trace_points)
        row = {**task, "n": instance.n, **result}
        if family == "tsplib" and result["best_physical_tuple"] is not None:
            raw = instance.raw_length(result["best_physical_tuple"])
            row["best_raw_length"] = raw
            row["published_full_optimum"] = instance.published_optimum if ratio == 1.0 else None
            row["full_tour_relative_gap"] = (
                (raw - instance.published_optimum) / instance.published_optimum
                if ratio == 1.0 else None)
        else:
            row.update({"best_raw_length": None, "published_full_optimum": None,
                        "full_tour_relative_gap": None})
        for item in trace:
            item.update({name: task[name] for name in
                         ("run_id", "family", "instance_key", "instance_name",
                          "instance_id", "ratio", "k", "method", "seed", "budget")})
        return row, trace
    except Exception as error:
        row = {**task, "n": instance.n, "failure_status": type(error).__name__,
               "failure_message": str(error), "failure_traceback": traceback.format_exc(),
               "proposal_budget": budget, "proposals": None,
               "valid_objective_calls": None, "invalid_decoder_proposals": None,
               "best_value": None, "best_physical_tuple": None}
        return row, []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--choices", required=True, type=Path)
    parser.add_argument("--tsplib", required=True, type=Path)
    parser.add_argument("--code-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if "FROZEN" not in args.protocol.name.upper():
        raise SystemExit("held-out execution requires an explicitly frozen v2 protocol")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty final directory")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_hash = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    code_manifest_hash = verify_manifest(args.code_manifest, Path(__file__).resolve().parent)
    source_manifest_hash = verify_manifest(args.source_manifest, args.source_manifest.parent)
    choices_bytes = args.choices.read_bytes()
    choices_hash = hashlib.sha256(choices_bytes).hexdigest()
    choices = json.loads(choices_bytes)
    if choices["protocol_sha256"] != protocol_hash:
        raise SystemExit("CMA choices were not frozen under this protocol hash")
    if choices["execution_code_manifest_sha256"] != code_manifest_hash:
        raise SystemExit("execution code manifest differs from the training freeze")
    if choices["data_source_manifest_sha256"] != source_manifest_hash:
        raise SystemExit("data source manifest differs from the training freeze")
    sigmas = {name: float(value) for name, value in choices["selected_sigma"].items()}

    instances, instance_records = {}, []
    for n in PATH_SIZES:
        for instance_id in PATH_IDS:
            instance = generate_v2_path(n, instance_id)
            key = f"path:{n}:{instance_id}"
            instances[key] = instance
            record = {"instance_key": key, "family": "path", "n": n,
                      "instance_id": instance_id,
                      "rng_namespace": [hex(BASE_NAMESPACE), 200, n, instance_id],
                      "node_values": instance.node_values,
                      "edge_values": instance.edge_values, "exact_optima": {}}
            if n == 12:
                for ratio in RATIOS:
                    k = rounded_k(n, ratio)
                    optimum, witness = exact_optimum(instance, k)
                    record["exact_optima"][str(k)] = {"value": optimum, "witness": witness}
            instance_records.append(record)
    for instance_id, name in enumerate(SELECTED_TSPLIB):
        instance = load_tsplib(args.tsplib / f"{name}.tsp", instance_id)
        key = f"tsplib:{name}"
        instances[key] = instance
        instance_records.append({"instance_key": key, **instance.as_dict()})
    (args.output / "instances.json").write_text(
        json.dumps(instance_records, separators=(",", ":")) + "\n", encoding="utf-8")

    tasks = []
    for n in PATH_SIZES:
        for instance_id in PATH_IDS:
            key = f"path:{n}:{instance_id}"
            for ratio in RATIOS:
                k = rounded_k(n, ratio)
                for method in METHODS:
                    for seed in SEEDS:
                        tasks.append({"run_id": f"path-{n}-{instance_id}-{k}-{method}-{seed}",
                                      "family": "path", "instance_key": key,
                                      "instance_name": f"generated_path_{n}_{instance_id}",
                                      "instance_id": instance_id, "ratio": ratio, "k": k,
                                      "method": method, "seed": seed, "budget": 5000})
    for instance_id, name in enumerate(SELECTED_TSPLIB):
        instance = instances[f"tsplib:{name}"]
        for ratio in RATIOS:
            k = rounded_k(instance.n, ratio)
            budget = 20000 if name in LONG_NAMES and ratio in LONG_RATIOS else 5000
            for method in METHODS:
                for seed in SEEDS:
                    tasks.append({"run_id": f"tsplib-{name}-{k}-{method}-{seed}",
                                  "family": "tsplib", "instance_key": f"tsplib:{name}",
                                  "instance_name": name, "instance_id": instance_id,
                                  "ratio": ratio, "k": k, "method": method,
                                  "seed": seed, "budget": budget})
    if len(tasks) != 19800 or sum(task["budget"] for task in tasks) != 108_900_000:
        raise AssertionError("planned grid or proposal total changed")

    started = perf_counter()
    run_path, trace_path = args.output / "final_runs.jsonl", args.output / "final_traces.jsonl"
    failures = 0
    context = mp.get_context("spawn")
    with run_path.open("w", encoding="utf-8") as run_file, trace_path.open("w", encoding="utf-8") as trace_file:
        with context.Pool(args.workers, initializer=_init_worker,
                          initargs=(instances, sigmas)) as pool:
            for completed, (row, trace) in enumerate(pool.imap(_run_task, tasks, chunksize=4), 1):
                run_file.write(json.dumps(row, separators=(",", ":")) + "\n")
                for item in trace:
                    trace_file.write(json.dumps(item, separators=(",", ":")) + "\n")
                failures += bool(row.get("failure_status"))
                if completed % 200 == 0:
                    run_file.flush(); trace_file.flush()
                    print(f"v2 {completed}/{len(tasks)} failures={failures}", flush=True)
    environment = {
        "protocol_sha256": protocol_hash, "choices_sha256": choices_hash,
        "execution_code_manifest_sha256": code_manifest_hash,
        "data_source_manifest_sha256": source_manifest_hash,
        "run_count": len(tasks), "total_proposal_budget": sum(t["budget"] for t in tasks),
        "workers": args.workers, "elapsed_seconds": perf_counter() - started,
        "failures": failures, "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "cma": version("cma"),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }
    (args.output / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(environment, indent=2))


if __name__ == "__main__":
    main()
