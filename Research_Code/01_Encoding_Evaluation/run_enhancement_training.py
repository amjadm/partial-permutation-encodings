#!/usr/bin/env python3
"""Generate all scrambles, run equal-effort training, and freeze selections."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from enhancement.rank_order_study import (
    CANDIDATES, CHECKPOINTS, ENCODINGS, EVAL_IDS, K, N, OPTIMIZERS, TRAIN_IDS,
    TRAIN_SEEDS, generate_path_instance, generate_scramble, initial_candidate,
    load_scramble, run_continuous,
)
from enhancement.study_io import (load_run_bundles, materialize_jsonl, sha256,
                                  verify_manifest, write_json, write_manifest,
                                  write_run_bundle)


_INSTANCES = {}
_SCRAMBLES = {}


def _init_worker(instances, map_paths):
    global _INSTANCES, _SCRAMBLES
    _INSTANCES = instances
    _SCRAMBLES = {index: load_scramble(Path(path)) for index, path in map_paths.items()}


def _run(task):
    instance = _INSTANCES[task["index"]]
    initial = initial_candidate(0, task["index"], task["seed"])
    try:
        result, trace = run_continuous(
            task["optimizer"], task["encoding"], task["configuration"],
            instance, initial, 5000, task["seed"], 0, task["index"],
            _SCRAMBLES[task["index"]])
        row = {**task, "n": N, "k": K, **result}
        for item in trace:
            item.update({key: task[key] for key in (
                "run_id", "stage", "instance_id", "index", "seed", "optimizer",
                "encoding", "configuration", "method")})
        return row, trace
    except Exception as error:
        return ({**task, "n": N, "k": K, "failure_status": type(error).__name__,
                 "failure_message": str(error), "failure_traceback": traceback.format_exc()}, [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--code-manifest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise SystemExit("refusing to overwrite a nonempty training directory")
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 1024**3:
        raise SystemExit("launch requires at least 1 GiB free space")
    protocol_hash = sha256(args.protocol)
    if protocol_hash != "4c82af4f76032f1de2a3df8f321128534cdf2ed06d3003c65a61821f0fe3ef1e":
        raise SystemExit("unexpected frozen protocol hash")
    code_hash = verify_manifest(args.code_manifest, Path(__file__).resolve().parent)

    # Generate and hash every training and held-out mapping before constructing
    # or evaluating a single objective instance.
    map_dir = args.output / "scramble_maps"
    if nonempty:
        map_manifest = map_dir / "MANIFEST.sha256"
        verify_manifest(map_manifest, map_dir)
        map_records = json.loads((args.output / "scramble_maps.json").read_text())
    else:
        map_dir.mkdir()
        map_records = []
        for stage, ids in ((0, TRAIN_IDS), (1, EVAL_IDS)):
            for index, instance_id in enumerate(ids):
                path = map_dir / f"scramble_stage{stage}_index{index}_{instance_id}.npy"
                np.save(path, generate_scramble(stage, index), allow_pickle=False)
                map_records.append({"stage": stage, "index": index,
                                    "instance_id": instance_id, "path": path.name,
                                    "sha256": sha256(path)})
        map_manifest = write_manifest(map_dir)
        write_json(args.output / "scramble_maps.json", map_records)
    map_manifest_hash = sha256(map_manifest)

    instances = {index: generate_path_instance(0, index, instance_id)
                 for index, instance_id in enumerate(TRAIN_IDS)}
    instance_payload = [
        {"stage": 0, "index": index, "instance_id": instance.instance_id,
         "rng_entropy": [20260926, 1102, 0, index],
         "node_values": instance.node_values, "edge_values": instance.edge_values}
        for index, instance in instances.items()]
    if nonempty:
        if json.loads((args.output / "training_instances.json").read_text()) != instance_payload:
            raise SystemExit("resumed training instances differ")
    else:
        write_json(args.output / "training_instances.json", instance_payload)
    map_paths = {index: str(map_dir / f"scramble_stage0_index{index}_{instance_id}.npy")
                 for index, instance_id in enumerate(TRAIN_IDS)}
    tasks = []
    for index, instance_id in enumerate(TRAIN_IDS):
        for seed in TRAIN_SEEDS:
            for optimizer in OPTIMIZERS:
                for encoding in ENCODINGS:
                    for configuration in range(5):
                        method = f"{encoding}_{optimizer}"
                        tasks.append({
                            "run_id": f"train-{index}-{seed}-{method}-c{configuration}",
                            "stage": "training", "index": index,
                            "instance_id": instance_id, "seed": seed,
                            "optimizer": optimizer, "encoding": encoding,
                            "configuration": configuration, "method": method,
                            "parameter_value": CANDIDATES[optimizer][configuration],
                            "budget": 5000,
                        })
    if len(tasks) != 1080:
        raise AssertionError("training grid changed")

    started = perf_counter(); failures = 0
    run_path = args.output / "training_runs.jsonl"
    trace_path = args.output / "training_traces.jsonl"
    bundle_dir = args.output / "committed_runs"
    completed_ids = set(load_run_bundles(bundle_dir, CHECKPOINTS))
    remaining = [task for task in tasks if task["run_id"] not in completed_ids]
    context = mp.get_context("spawn")
    with context.Pool(args.workers, initializer=_init_worker,
                      initargs=(instances, map_paths)) as pool:
        for completed, (row, trace) in enumerate(pool.imap(_run, remaining, chunksize=2), 1):
            if row.get("failure_status"):
                failed = args.output / "failed_runs"
                write_run_bundle(failed, row["run_id"], row, trace)
                pool.terminate()
                raise SystemExit(f"training stopped on failed run {row['run_id']}")
            write_run_bundle(bundle_dir, row["run_id"], row, trace)
            if completed % 50 == 0:
                if shutil.disk_usage(args.output).free < 256 * 1024**2:
                    pool.terminate()
                    raise SystemExit("runtime free-space guard stopped training below 256 MiB")
                print(f"training {len(completed_ids)+completed}/{len(tasks)} failures={failures}",
                      flush=True)
    if failures:
        raise SystemExit(f"training produced {failures} failures")

    materialize_jsonl(bundle_dir, tasks, run_path, trace_path, CHECKPOINTS)
    records = [json.loads(line) for line in run_path.read_text().splitlines()]
    if len(records) != len(tasks) or len({row["run_id"] for row in records}) != len(tasks):
        raise SystemExit("training grid incomplete after execution")
    choices = {}
    scores = []
    for optimizer in OPTIMIZERS:
        for encoding in ENCODINGS:
            candidates = []
            for configuration, value in enumerate(CANDIDATES[optimizer]):
                rows = [row for row in records if row["optimizer"] == optimizer and
                        row["encoding"] == encoding and
                        row["configuration"] == configuration]
                per_instance = []
                for index in range(len(TRAIN_IDS)):
                    values = [row["best_value"] for row in rows if row["index"] == index]
                    if len(values) != len(TRAIN_SEEDS):
                        raise AssertionError("training cell incomplete")
                    per_instance.append(float(np.mean(values)))
                score = float(np.mean(per_instance))
                candidates.append((configuration, score))
                scores.append({"optimizer": optimizer, "encoding": encoding,
                               "configuration": configuration, "parameter_value": value,
                               "mean_final_objective": score,
                               "instance_means": per_instance})
            minimum = min(score for _configuration, score in candidates)
            selected = min(configuration for configuration, score in candidates
                           if score <= minimum + 1e-12)
            choices[f"{encoding}_{optimizer}"] = {
                "configuration": selected,
                "parameter_value": CANDIDATES[optimizer][selected],
                "mean_final_objective": dict(candidates)[selected],
            }
    choice_payload = {
        "status": "frozen before held-out objective generation/evaluation",
        "protocol_sha256": protocol_hash,
        "execution_code_manifest_sha256": code_hash,
        "scramble_manifest_sha256": map_manifest_hash,
        "training_run_count": len(tasks), "training_proposals": 5_400_000,
        "selection_metric": "mean final objective after seed averaging within six instances",
        "tie_rule": "within 1e-12 choose earliest listed candidate",
        "candidates": CANDIDATES, "selected": choices, "scores": scores,
    }
    choice_path = args.output / "FROZEN_ENHANCEMENT_CHOICES.json"
    write_json(choice_path, choice_payload)
    choice_hash = sha256(choice_path)
    (args.output / "FROZEN_ENHANCEMENT_CHOICES.sha256").write_text(
        f"{choice_hash}  {choice_path.name}\n", encoding="utf-8")
    write_json(args.output / "environment.json", {
        "protocol_sha256": protocol_hash, "execution_code_manifest_sha256": code_hash,
        "scramble_manifest_sha256": map_manifest_hash, "choices_sha256": choice_hash,
        "workers": args.workers, "elapsed_seconds": perf_counter() - started,
        "run_count": len(tasks), "proposal_count": 5_400_000,
        "failures": failures, "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "cma": version("cma"),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "NUMEXPR_NUM_THREADS")},
    })
    print(json.dumps({"selected": choices, "choices_sha256": choice_hash,
                      "elapsed_seconds": perf_counter() - started}, indent=2))


if __name__ == "__main__":
    main()
