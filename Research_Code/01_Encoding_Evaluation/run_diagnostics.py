#!/usr/bin/env python3
"""Run decoder-locality and binary64 diagnostics from archived PILOT_V1."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from encoding_eval import (
    dissertation_unrank,
    lexicographic_unrank,
    random_keys_decode,
)
from encoding_eval.experiments import FAMILY_ID, generate_instance, seeded_rng


DECODERS = ("block", "lex", "keys")
NS = (8, 12, 20)
SIGMAS = (1e-12, 1e-6, 1e-3, 0.05, 0.25)


def ks(n: int) -> tuple[int, ...]:
    return (n // 4, n // 2, n)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decode_scalar(decoder: str, x: float, n: int, k: int):
    total = math.perm(n, k)
    rank = round((total - 1) * x)
    if not 0 <= rank < total:
        return None, rank, "out_of_range_rank"
    if decoder == "block":
        return dissertation_unrank(rank, n, k), rank, ""
    return lexicographic_unrank(rank, n, k), rank, ""


def pair_metrics(first, second):
    common = set(first) & set(second)
    h = len(common)
    membership = 1.0 - h / len(first)
    kendall = None
    if h >= 2:
        first_shared = [x for x in first if x in common]
        second_position = {x: i for i, x in enumerate(second) if x in common}
        inversions = sum(second_position[first_shared[i]] > second_position[first_shared[j]]
                         for i in range(h) for j in range(i + 1, h))
        kendall = inversions / math.comb(h, 2)
    return membership, h, kendall


def randbelow_big(rng: np.random.Generator, upper: int) -> int:
    """Deterministic arbitrary-precision sample in range(upper)."""
    if upper <= 0:
        raise ValueError("upper must be positive")
    byte_count = (upper.bit_length() + 7) // 8
    return int.from_bytes(rng.bytes(byte_count), "little") % upper


def perturbation_diagnostics() -> list[dict]:
    rows = []
    for n in NS:
        objectives = {family: generate_instance(family, n, 100)
                      for family in ("subset", "order", "path")}
        for k in ks(n):
            for decoder_index, decoder in enumerate(DECODERS):
                dimension = n if decoder == "keys" else 1
                for sigma_index, sigma in enumerate(SIGMAS):
                    rng = seeded_rng(60, n, k, decoder_index, sigma_index)
                    for pair_id in range(500):
                        x = rng.random(dimension)
                        rejected = 0
                        for attempt in range(1, 10_001):
                            y = x + rng.normal(0.0, sigma, size=dimension)
                            if np.all((0.0 <= y) & (y <= 1.0)):
                                break
                            rejected += 1
                        else:
                            rows.append({"n": n, "k": k, "decoder": decoder,
                                         "sigma": sigma, "pair_id": pair_id,
                                         "dimension": dimension, "numeric_step": None,
                                         "rejected_draws": rejected, "rank_before": None,
                                         "rank_after": None, "decode_status": "rejection_limit_exceeded",
                                         "no_change": None, "membership_distance": None,
                                         "common_items": None, "kendall_shared": None,
                                         "block_crossing": None, "subset_abs_change": None,
                                         "order_abs_change": None, "path_abs_change": None})
                            continue
                        if decoder == "keys":
                            first = random_keys_decode(x, k)
                            second = random_keys_decode(y, k)
                            rank_before = rank_after = None
                            status = ""
                        else:
                            first, rank_before, status1 = decode_scalar(decoder, float(x[0]), n, k)
                            second, rank_after, status2 = decode_scalar(decoder, float(y[0]), n, k)
                            status = status1 or status2
                        if status:
                            metrics = (None,) * 3
                            changes = {family: None for family in objectives}
                            no_change = None
                            block_crossing = None
                        else:
                            metrics = pair_metrics(first, second)
                            changes = {family: abs(obj.objective(first) - obj.objective(second))
                                       for family, obj in objectives.items()}
                            no_change = first == second
                            block_crossing = ((rank_before // math.factorial(k)) !=
                                              (rank_after // math.factorial(k))) if decoder == "block" else None
                        rows.append({"n": n, "k": k, "decoder": decoder,
                                     "sigma": sigma, "pair_id": pair_id,
                                     "dimension": dimension,
                                     "numeric_step": float(np.linalg.norm(y - x)),
                                     "rejected_draws": rejected, "rank_before": rank_before,
                                     "rank_after": rank_after, "decode_status": status,
                                     "no_change": no_change, "membership_distance": metrics[0],
                                     "common_items": metrics[1], "kendall_shared": metrics[2],
                                     "block_crossing": block_crossing,
                                     "subset_abs_change": changes["subset"],
                                     "order_abs_change": changes["order"],
                                     "path_abs_change": changes["path"]})
    return rows


def exact_adjacency_diagnostics() -> list[dict]:
    rows = []
    for n in NS:
        for k in ks(n):
            total = math.perm(n, k)
            rng = seeded_rng(70, n, k)
            sampled = set()
            while len(sampled) < min(500, total - 1):
                sampled.add(randbelow_big(rng, total - 1))
            for decoder in ("block", "lex"):
                unrank = dissertation_unrank if decoder == "block" else lexicographic_unrank
                for sample_id, rank in enumerate(sorted(sampled)):
                    first, second = unrank(rank, n, k), unrank(rank + 1, n, k)
                    membership, h, kendall = pair_metrics(first, second)
                    rows.append({"n": n, "k": k, "decoder": decoder,
                                 "record_type": "uniform_adjacent", "sample_id": sample_id,
                                 "rank_before": rank, "rank_after": rank + 1,
                                 "membership_distance": membership, "common_items": h,
                                 "kendall_shared": kendall,
                                 "block_crossing": ((rank // math.factorial(k)) !=
                                                    ((rank + 1) // math.factorial(k)))
                                                    if decoder == "block" else None})
            block_count = math.comb(n, k)
            boundary_numbers = range(1, block_count)
            if block_count - 1 > 500:
                boundary_numbers = sorted(int(x) for x in
                                          rng.choice(np.arange(1, block_count), 500, replace=False))
            for sample_id, block in enumerate(boundary_numbers):
                after = block * math.factorial(k)
                before = after - 1
                first = dissertation_unrank(before, n, k)
                second = dissertation_unrank(after, n, k)
                membership, h, kendall = pair_metrics(first, second)
                rows.append({"n": n, "k": k, "decoder": "block",
                             "record_type": "block_boundary", "sample_id": sample_id,
                             "rank_before": before, "rank_after": after,
                             "membership_distance": membership, "common_items": h,
                             "kendall_shared": kendall, "block_crossing": True})
    return rows


def interesting_ranks(total: int, rng: np.random.Generator) -> list[int]:
    maximum = total - 1
    ranks = {0, maximum}
    if maximum >= 1:
        ranks.update((1, maximum - 1))
    threshold = 2**53
    ranks.update(x for x in range(threshold - 3, threshold + 4) if 0 <= x <= maximum)
    power = 1
    while power <= maximum:
        ranks.update(x for x in (power - 1, power, power + 1) if 0 <= x <= maximum)
        power *= 2
    for _ in range(200):
        # Generator.integers cannot sample arbitrary Python integer ranges.
        ranks.add(randbelow_big(rng, total))
    return sorted(ranks)


def numerical_diagnostics() -> tuple[list[dict], list[dict]]:
    summaries, samples = [], []
    for n in (8, 12, 20, 30, 50, 100, 300):
        for k in ks(n):
            total = math.perm(n, k)
            maximum = total - 1
            try:
                float_max = float(maximum)
                finite = math.isfinite(float_max)
                ulp = math.ulp(float_max) if finite else None
                float_error = ""
            except OverflowError:
                float_max, finite, ulp, float_error = None, False, None, "OverflowError"
            rng = seeded_rng(80, n, k)
            rank_values = interesting_ranks(total, rng)
            direct_groups: dict[float, int] = {}
            normalized_groups: dict[float, int] = {}
            endpoint_status = ""
            endpoint_decoded = None
            for rank in rank_values:
                try:
                    as_float = float(rank)
                    direct_roundtrip = int(as_float)
                    direct_status = "" if direct_roundtrip == rank else "changed"
                    direct_groups[as_float] = direct_groups.get(as_float, 0) + 1
                except OverflowError:
                    as_float = direct_roundtrip = None
                    direct_status = "overflow"
                try:
                    normalized = rank / maximum if maximum else 0.0
                    reconstructed = round(maximum * normalized)
                    if not 0 <= reconstructed < total:
                        normalized_status = "out_of_range_rank"
                    elif reconstructed != rank:
                        normalized_status = "changed"
                    else:
                        normalized_status = ""
                    normalized_groups[normalized] = normalized_groups.get(normalized, 0) + 1
                except OverflowError:
                    normalized = reconstructed = None
                    normalized_status = "overflow"
                if rank == maximum:
                    endpoint_status = normalized_status
                    endpoint_decoded = reconstructed
                samples.append({"n": n, "k": k, "search_space_size": str(total),
                                "exact_rank": str(rank), "direct_float": as_float,
                                "direct_roundtrip_rank": None if direct_roundtrip is None else str(direct_roundtrip),
                                "direct_status": direct_status, "normalized_x": normalized,
                                "normalized_roundtrip_rank": None if reconstructed is None else str(reconstructed),
                                "normalized_status": normalized_status})
            summaries.append({
                "n": n, "k": k, "search_space_size": str(total),
                "max_rank": str(maximum), "bit_length": maximum.bit_length(),
                "max_rank_exceeds_2^53": maximum > 2**53,
                "finite_float_conversion": finite, "float_conversion_error": float_error,
                "float_max": float_max, "ulp_near_float_max": ulp,
                "sample_count": len(rank_values),
                "direct_float_collision_groups": sum(v > 1 for v in direct_groups.values()),
                "normalized_float_collision_groups": sum(v > 1 for v in normalized_groups.values()),
                "normalized_changed_samples": sum(
                    row["normalized_status"] == "changed" for row in samples
                    if row["n"] == n and row["k"] == k),
                "normalized_overflow_samples": sum(
                    row["normalized_status"] == "overflow" for row in samples
                    if row["n"] == n and row["k"] == k),
                "endpoint_decoded_rank": None if endpoint_decoded is None else str(endpoint_decoded),
                "endpoint_status": endpoint_status,
                "block_normalized_width": math.factorial(k) / maximum if maximum else 1.0,
                "inverse_subset_count_approx": 1.0 / math.comb(n, k),
            })
    return summaries, samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    perturbations = perturbation_diagnostics()
    print(f"perturbation pairs: {len(perturbations)}", flush=True)
    exact = exact_adjacency_diagnostics()
    print(f"exact adjacency records: {len(exact)}", flush=True)
    summaries, samples = numerical_diagnostics()
    write_csv(output / "decoder_perturbations.csv", perturbations)
    write_csv(output / "exact_adjacency.csv", exact)
    write_csv(output / "numerical_summary.csv", summaries)
    write_csv(output / "numerical_samples.csv", samples)
    metadata = {"perturbation_pair_count": len(perturbations),
                "exact_adjacency_record_count": len(exact),
                "numerical_condition_count": len(summaries),
                "numerical_sample_count": len(samples),
                "perturbation_pairs_per_condition": 500,
                "exact_uniform_adjacent_per_condition": 500,
                "instance_id_for_objective_change": 100}
    (output / "diagnostics_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
