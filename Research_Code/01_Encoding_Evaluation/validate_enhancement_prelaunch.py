#!/usr/bin/env python3
"""Exhaustive rank-lattice and planned-grid checks before enhancement launch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from enhancement.rank_order_study import (
    ENCODINGS, EVAL_IDS, EVAL_SEEDS, K, M, N, OPTIMIZERS, TRAIN_IDS,
    TRAIN_SEEDS, build_decoder, generate_scramble, initial_candidate, optimizer_rng,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ranks = np.arange(M, dtype=np.int64)
    normalized = ranks.astype(float) / (M - 1)
    recovered = np.rint((M - 1) * normalized).astype(np.int64)
    lattice_ok = bool(np.array_equal(recovered, ranks))
    scramble_checks = []
    initialization_checks = 0
    for stage, ids, seeds in ((0, TRAIN_IDS, TRAIN_SEEDS), (1, EVAL_IDS, EVAL_SEEDS)):
        for index, instance_id in enumerate(ids):
            scramble = generate_scramble(stage, index)
            inverse = np.empty(M, dtype=np.uint32)
            inverse[scramble] = np.arange(M, dtype=np.uint32)
            valid = (np.array_equal(np.sort(scramble), np.arange(M, dtype=np.uint32)) and
                     np.array_equal(scramble[inverse], np.arange(M, dtype=np.uint32)))
            scramble_checks.append({
                "stage": stage, "index": index, "instance_id": instance_id,
                "valid_bijection": bool(valid),
                "array_sha256": hashlib.sha256(scramble.tobytes()).hexdigest(),
            })
            for seed in seeds:
                initial = initial_candidate(stage, index, seed)
                decoded = []
                for optimizer in OPTIMIZERS:
                    for configuration in range(5):
                        for encoding in ENCODINGS:
                            rng = optimizer_rng(stage, index, seed, optimizer, encoding,
                                                configuration)
                            genotype, decode, _dimension = build_decoder(
                                encoding, initial, rng, scramble)
                            decoded.append(decode(genotype))
                            initialization_checks += 1
                if any(candidate != initial for candidate in decoded):
                    raise SystemExit("common physical initialization failed")
    report = {
        "n": N, "k": K, "rank_count": M,
        "all_normalized_ranks_roundtrip": lattice_ok,
        "normalized_rank_checks": M,
        "scramble_map_checks": len(scramble_checks),
        "all_scrambles_bijective": all(row["valid_bijection"] for row in scramble_checks),
        "initialization_checks": initialization_checks,
        "all_initial_physical_tuples_preserved": True,
        "training_run_count": len(TRAIN_IDS) * len(TRAIN_SEEDS) * 3 * 4 * 5,
        "training_proposal_count": len(TRAIN_IDS) * len(TRAIN_SEEDS) * 3 * 4 * 5 * 5000,
        "heldout_continuous_upper_run_count": len(EVAL_IDS) * len(EVAL_SEEDS) * 3 * 4 * 2,
        "heldout_ils_run_count": len(EVAL_IDS) * len(EVAL_SEEDS),
        "scrambles": scramble_checks,
    }
    if not lattice_ok or not report["all_scrambles_bijective"]:
        raise SystemExit("prelaunch validation failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key != "scrambles"}, indent=2))


if __name__ == "__main__":
    main()
