#!/usr/bin/env python3
"""Run the prospectively separated CMA scale training for Article 01 v2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from encoding_eval import ObjectRelabeling
from encoding_eval.experiments import BASE_NAMESPACE
from encoding_eval.v2_benchmarks import generate_v2_path
from encoding_eval.v2_optimizers import run_cma_v2


SIGMAS = (0.001, 0.01, 0.05, 0.15, 0.3)
ENCODINGS = ("block", "lex", "key")
CONDITIONS = ((12, 6), (50, 25), (100, 50))
INSTANCE_IDS = (1000, 1001, 1002)
SEEDS = (100, 101)


def verify_manifest(path: Path, base: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        actual = hashlib.sha256((base / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"manifest mismatch: {relative}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial_candidate(n: int, k: int, instance_id: int, seed: int) -> tuple[int, ...]:
    rng = np.random.default_rng(np.random.SeedSequence(
        [BASE_NAMESPACE, 210, 1, n, k, instance_id, seed]))
    return tuple(int(x) for x in rng.choice(n, size=k, replace=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--code-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    args = parser.parse_args()
    if "FROZEN" not in args.protocol.name.upper():
        raise SystemExit("training requires an explicitly frozen v2 protocol")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty training directory")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_hash = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    code_manifest_hash = verify_manifest(args.code_manifest, Path(__file__).resolve().parent)
    source_manifest_hash = verify_manifest(args.source_manifest, args.source_manifest.parent)
    run_path, trace_path = args.output / "training_runs.jsonl", args.output / "training_traces.jsonl"
    records = []
    with run_path.open("w", encoding="utf-8") as run_file, trace_path.open("w", encoding="utf-8") as trace_file:
        for n, k in CONDITIONS:
            for instance_id in INSTANCE_IDS:
                instance = generate_v2_path(n, instance_id)
                relabeling = ObjectRelabeling(tuple(range(n)))
                for seed in SEEDS:
                    initial = initial_candidate(n, k, instance_id, seed)
                    for encoding in ENCODINGS:
                        for sigma in SIGMAS:
                            result, trace = run_cma_v2(
                                encoding, instance, k, relabeling, initial,
                                budget=1000, seed=seed, label_id=0,
                                trace_points=(1, 100, 500, 1000), sigma0=sigma,
                                population_size=40)
                            row = {"phase": "v2_cma_training", "family": "path",
                                   "n": n, "k": k, "instance_id": instance_id,
                                   "seed": seed, "encoding": encoding, "sigma0": sigma,
                                   **result}
                            run_file.write(json.dumps(row, separators=(",", ":")) + "\n")
                            for checkpoint in trace:
                                trace_file.write(json.dumps({
                                    "family": "path", "n": n, "k": k,
                                    "instance_id": instance_id, "seed": seed,
                                    "encoding": encoding, "sigma0": sigma, **checkpoint,
                                }, separators=(",", ":")) + "\n")
                            records.append(row)
    selected = {}
    score_table = []
    for encoding in ENCODINGS:
        sigma_scores = []
        for sigma in SIGMAS:
            condition_means = []
            for n, k in CONDITIONS:
                values = [row["best_value"] for row in records
                          if row["encoding"] == encoding and row["sigma0"] == sigma
                          and row["n"] == n and row["k"] == k]
                condition_means.append(float(np.mean(values)))
            score = float(np.mean(condition_means))
            sigma_scores.append((sigma, score))
            score_table.append({"encoding": encoding, "sigma0": sigma,
                                "equal_condition_mean_objective": score,
                                "condition_means": condition_means})
        minimum = min(score for _sigma, score in sigma_scores)
        selected[encoding] = max(sigma for sigma, score in sigma_scores
                                 if score <= minimum + 1e-12)
    choices = {
        "status": "frozen before held-out v2 generation/evaluation",
        "protocol_sha256": protocol_hash,
        "execution_code_manifest_sha256": code_manifest_hash,
        "data_source_manifest_sha256": source_manifest_hash,
        "selection_metric": "equal-condition mean final normalized path objective",
        "tie_rule": "within 1e-12 of minimum choose largest sigma",
        "candidate_sigmas": SIGMAS, "conditions": CONDITIONS,
        "instance_ids": INSTANCE_IDS, "seeds": SEEDS,
        "budget": 1000, "population_size": 40,
        "selected_sigma": selected, "score_table": score_table,
    }
    payload = (json.dumps(choices, indent=2, sort_keys=True) + "\n").encode()
    choice_path = args.output / "FROZEN_V2_CMA_CHOICES.json"
    choice_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (args.output / "FROZEN_V2_CMA_CHOICES.sha256").write_text(
        f"{digest}  {choice_path.name}\n", encoding="utf-8")
    print(json.dumps({"training_runs": len(records), "selected_sigma": selected,
                      "choices_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
