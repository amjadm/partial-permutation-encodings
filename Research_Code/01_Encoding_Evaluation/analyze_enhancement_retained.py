#!/usr/bin/env python3
"""Post-hoc retained-data analyses authorized by the 2026-09-26 plan.

This script reads the immutable v2 JSONL records and writes to a separate
enhancement directory.  The physical source, rather than an algorithm seed, is
the unit for every paired effect.  Checkpoint summaries use observed records
only and do not interpolate in proposal count or wall time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY = (
    ("generated_path_n12_k6", "path", "path_n12_k6"),
    ("tsplib_half_selection", "tsplib", "tsplib_r0.5"),
)
ALGORITHMS = ("cma", "de", "pso")
CONTRASTS = ("block", "lex")
CHECKPOINTS = (100, 500, 1000, 2000, 5000)
TOLERANCE = 1e-12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as stream:
        return pd.DataFrame(json.loads(line) for line in stream if line.strip())


def primary_domain_mask(frame: pd.DataFrame, domain: str) -> pd.Series:
    if domain == "generated_path_n12_k6":
        return ((frame.family == "path") & (frame.k == 6) &
                frame.instance_key.str.startswith("path:12:"))
    if domain == "tsplib_half_selection":
        return (frame.family == "tsplib") & np.isclose(frame.ratio, 0.5)
    raise ValueError(f"unknown domain {domain!r}")


def win_tie_loss(values: np.ndarray, tolerance: float = TOLERANCE) -> tuple[int, int, int]:
    """Return key wins, ties, and scalar wins for scalar-minus-key effects."""
    values = np.asarray(values, dtype=float)
    return (int(np.sum(values > tolerance)), int(np.sum(np.abs(values) <= tolerance)),
            int(np.sum(values < -tolerance)))


def leave_one_out_means(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("leave-one-out values must be a finite vector of length at least two")
    return (values.sum() - values) / (len(values) - 1)


def paired_effect_summary(differences: np.ndarray, scalar: np.ndarray,
                          key: np.ndarray) -> dict:
    differences = np.asarray(differences, dtype=float)
    scalar = np.asarray(scalar, dtype=float)
    key = np.asarray(key, dtype=float)
    if not (differences.ndim == scalar.ndim == key.ndim == 1 and
            len(differences) == len(scalar) == len(key) >= 2):
        raise ValueError("paired inputs must be equal-length vectors")
    if not (np.isfinite(differences).all() and np.isfinite(scalar).all() and
            np.isfinite(key).all() and np.all(scalar > 0)):
        raise ValueError("paired inputs must be finite and scalar objectives positive")
    if not np.allclose(differences, scalar - key, atol=1e-14, rtol=0):
        raise ValueError("differences do not equal scalar minus key")
    wins, ties, losses = win_tie_loss(differences)
    loo = leave_one_out_means(differences)
    sd = float(np.std(differences, ddof=1))
    df = len(differences) - 1
    correction = 1.0 - 3.0 / (4.0 * df - 1.0)
    dz = float(np.mean(differences) / sd) if sd > 0 else math.inf
    relative = differences / scalar
    return {
        "source_count": len(differences),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "paired_difference_sd": sd,
        "standardized_paired_mean_dz": dz,
        "hedges_corrected_dz": correction * dz,
        "key_wins": wins,
        "ties": ties,
        "scalar_wins": losses,
        "mean_relative_objective_reduction": float(np.mean(relative)),
        "median_relative_objective_reduction": float(np.median(relative)),
        "loo_mean_min": float(np.min(loo)),
        "loo_mean_max": float(np.max(loo)),
    }


def exact_signflip(values: np.ndarray) -> tuple[int, int, float]:
    """Independently enumerate the exact two-sided paired sign-flip test."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("sign-flip values must be a nonempty finite vector")
    observed = abs(float(np.mean(values)))
    extreme = 0
    total = 2 ** len(values)
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(sum(sign * value for sign, value in zip(signs, values)) /
                        len(values))
        extreme += statistic >= observed - 1e-15
    return extreme, total, extreme / total


def holm_adjust(pvalues: list[float]) -> list[float]:
    if not pvalues or any(not 0 <= value <= 1 for value in pvalues):
        raise ValueError("p-values must be a nonempty list in [0,1]")
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def source_means(frame: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    return (frame.groupby(["instance_key", "method"], as_index=False)[value_columns]
            .mean())


def contrast_vectors(frame: pd.DataFrame, scalar_method: str,
                     key_method: str, value: str) -> pd.DataFrame:
    wide = frame.pivot(index="instance_key", columns="method", values=value)
    if scalar_method not in wide or key_method not in wide:
        raise ValueError("contrast method missing")
    result = wide[[scalar_method, key_method]].dropna().copy()
    result.columns = ["scalar", "key"]
    result["difference"] = result.scalar - result.key
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty enhancement output directory")
    args.output.mkdir(parents=True, exist_ok=True)

    run_file = args.run_dir / "final_runs.jsonl"
    trace_file = args.run_dir / "final_traces.jsonl"
    runs = read_jsonl(run_file)
    traces = read_jsonl(trace_file)
    if len(runs) != 19_800 or len(traces) != 120_120:
        raise SystemExit("unexpected retained v2 row counts")

    effects = []
    audit_rows = []
    detailed_rows = []
    for domain, family, condition in PRIMARY:
        # The prospectively selected long trajectories continued to 20,000
        # proposals.  Primary effects always use each run's own retained 5,000
        # checkpoint, never its later final value.
        selected = traces[primary_domain_mask(traces, domain) &
                          (traces.proposals == 5000)].copy()
        means = source_means(selected, ["best_value"])
        for algorithm in ALGORITHMS:
            key_method = f"key_{algorithm}"
            for encoding in CONTRASTS:
                scalar_method = f"{encoding}_{algorithm}"
                paired = contrast_vectors(means, scalar_method, key_method, "best_value")
                if len(paired) != 12:
                    raise SystemExit(f"expected 12 physical sources for {domain}/{scalar_method}")
                summary = paired_effect_summary(
                    paired.difference.to_numpy(), paired.scalar.to_numpy(),
                    paired.key.to_numpy())
                identity = {
                    "domain": domain, "family": family, "condition": condition,
                    "algorithm": algorithm, "contrast": f"{encoding}_minus_key",
                    "scalar_method": scalar_method, "key_method": key_method,
                }
                effects.append({**identity, **summary})
                extreme, total, pvalue = exact_signflip(paired.difference.to_numpy())
                audit_rows.append({**identity, "mean_difference": summary["mean_difference"],
                                   "extreme_assignments": extreme,
                                   "total_assignments": total,
                                   "exact_signflip_p": pvalue})
                for instance_key, row in paired.iterrows():
                    detailed_rows.append({**identity, "instance_key": instance_key,
                                          "scalar_mean": row.scalar, "key_mean": row.key,
                                          "paired_difference": row.difference,
                                          "relative_objective_reduction":
                                          row.difference / row.scalar})

    adjusted = holm_adjust([row["exact_signflip_p"] for row in audit_rows])
    for row, value in zip(audit_rows, adjusted):
        row["holm_adjusted_p_12"] = value

    checkpoint_rows = []
    for domain, family, condition in PRIMARY:
        selected = traces[primary_domain_mask(traces, domain) &
                          traces.proposals.isin(CHECKPOINTS)].copy()
        for proposals in CHECKPOINTS:
            at_point = selected[selected.proposals == proposals]
            means = source_means(at_point, ["best_value", "elapsed_seconds"])
            for algorithm in ALGORITHMS:
                key_method = f"key_{algorithm}"
                for encoding in CONTRASTS:
                    scalar_method = f"{encoding}_{algorithm}"
                    quality = contrast_vectors(means, scalar_method, key_method,
                                               "best_value")
                    timing = contrast_vectors(means, scalar_method, key_method,
                                              "elapsed_seconds")
                    if len(quality) != 12 or not quality.index.equals(timing.index):
                        raise SystemExit("checkpoint source pairing failed")
                    wins, ties, losses = win_tie_loss(quality.difference.to_numpy())
                    ratios = timing.scalar.to_numpy() / timing.key.to_numpy()
                    checkpoint_rows.append({
                        "domain": domain, "family": family, "condition": condition,
                        "algorithm": algorithm, "contrast": f"{encoding}_minus_key",
                        "scalar_method": scalar_method, "key_method": key_method,
                        "proposals": proposals, "source_count": len(quality),
                        "mean_scalar_objective": quality.scalar.mean(),
                        "mean_key_objective": quality.key.mean(),
                        "mean_scalar_minus_key": quality.difference.mean(),
                        "key_wins": wins, "ties": ties, "scalar_wins": losses,
                        "mean_scalar_elapsed_seconds": timing.scalar.mean(),
                        "mean_key_elapsed_seconds": timing.key.mean(),
                        "median_source_elapsed_ratio_scalar_over_key":
                        float(np.median(ratios)),
                    })

    pd.DataFrame(effects).to_csv(args.output / "primary_paired_effect_sizes.csv",
                                 index=False)
    pd.DataFrame(detailed_rows).to_csv(
        args.output / "primary_source_level_effects.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(
        args.output / "independent_exact_holm_audit.csv", index=False)
    pd.DataFrame(checkpoint_rows).to_csv(
        args.output / "primary_checkpoint_time_quality.csv", index=False)

    stored = pd.read_csv(args.run_dir / "primary_contrasts.csv")
    computed = pd.DataFrame(audit_rows)
    merged = computed.merge(
        stored[["domain", "algorithm", "contrast", "mean_difference",
                "exact_signflip_p", "holm_adjusted_p_12"]],
        on=["domain", "algorithm", "contrast"], suffixes=("_new", "_stored"),
        validate="one_to_one")
    audit = {
        "analysis_status": "post-hoc retained-data enhancement",
        "new_performance_runs": 0,
        "run_rows": len(runs),
        "trace_rows": len(traces),
        "primary_contrasts": len(effects),
        "checkpoint_rows": len(checkpoint_rows),
        "source_is_pairing_unit": True,
        "seed_averaged_within_source": True,
        "checkpoint_interpolation": False,
        "all_primary_source_counts_12": all(row["source_count"] == 12 for row in effects),
        "mean_difference_matches_stored": bool(np.allclose(
            merged.mean_difference_new, merged.mean_difference_stored,
            atol=1e-15, rtol=0)),
        "exact_p_matches_stored": bool(np.array_equal(
            merged.exact_signflip_p_new, merged.exact_signflip_p_stored)),
        "holm_matches_stored": bool(np.array_equal(
            merged.holm_adjusted_p_12_new, merged.holm_adjusted_p_12_stored)),
        "identical_holm_value": sorted(computed.holm_adjusted_p_12.unique().tolist()),
        "input_sha256": {
            "final_runs.jsonl": sha256(run_file),
            "final_traces.jsonl": sha256(trace_file),
            "primary_contrasts.csv": sha256(args.run_dir / "primary_contrasts.csv"),
            "enhancement_plan": sha256(args.plan),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    if not all((audit["all_primary_source_counts_12"],
                audit["mean_difference_matches_stored"],
                audit["exact_p_matches_stored"], audit["holm_matches_stored"])):
        raise SystemExit("retained analysis audit failed")
    (args.output / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    with (args.output / "MANIFEST.sha256").open("w", encoding="utf-8") as stream:
        for path in sorted(args.output.glob("*")):
            if path.name == "MANIFEST.sha256" or not path.is_file():
                continue
            stream.write(f"{sha256(path)}  {path.name}\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
