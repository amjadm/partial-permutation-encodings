#!/usr/bin/env python3
"""Generate FINAL_V1 publication figures from retained analysis tables."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from encoding_eval.experiments import seeded_rng


COLORS = {
    "block_cma": "#0072B2", "lex_cma": "#D55E00", "key_cma": "#009E73",
    "direct": "#CC79A7", "uniform": "#666666",
    "block": "#0072B2", "lex": "#D55E00", "keys": "#009E73",
}
LABELS = {"block_cma": "Block-CMA", "lex_cma": "Lex-CMA",
          "key_cma": "Key-CMA", "direct": "Direct (1+1)",
          "uniform": "Uniform", "block": "Block", "lex": "Lex", "keys": "Keys"}


def save(fig, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def condition_label(family, n, k):
    name = {"path": "Directed path", "ktsp": "Rooted k-TSP", "order": "Order control"}[family]
    return f"{name}  n={n}, k={k}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    final_dir, pilot_dir, out = args.final.resolve(), args.pilot.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11,
                         "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "font.family": "DejaVu Sans"})

    per = pd.read_csv(final_dir / "per_instance_method_means.csv")
    condition_order = [
        ("path", 8, 2), ("path", 8, 4), ("path", 8, 8),
        ("path", 12, 3), ("path", 12, 6), ("path", 12, 12),
        ("ktsp", 12, 3), ("ktsp", 12, 6), ("ktsp", 12, 12),
        ("order", 12, 12),
    ]
    methods = ["block_cma", "lex_cma", "key_cma", "direct", "uniform"]
    rng = seeded_rng(91, 1)
    interval_rows = []
    for family, n, k in condition_order:
        for method in methods:
            values = per[(per.family == family) & (per.n == n) & (per.k == k) &
                         (per.method == method)].mean_gap.to_numpy()
            indices = rng.integers(0, len(values), size=(10_000, len(values)))
            estimates = values[indices].mean(axis=1)
            low, high = np.quantile(estimates, (0.025, 0.975))
            interval_rows.append({"family": family, "n": n, "k": k, "method": method,
                                  "mean_gap": values.mean(), "bootstrap_95_low": low,
                                  "bootstrap_95_high": high})
    intervals = pd.DataFrame(interval_rows)
    intervals.to_csv(final_dir / "condition_gap_bootstrap_intervals.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    offsets = np.linspace(-0.28, 0.28, len(methods))
    y = np.arange(len(condition_order))
    for offset, method in zip(offsets, methods):
        data = intervals[intervals.method == method]
        means = data.mean_gap.to_numpy()
        ax.errorbar(means, y + offset,
                    xerr=np.vstack((means - data.bootstrap_95_low.to_numpy(),
                                    data.bootstrap_95_high.to_numpy() - means)),
                    fmt="o", ms=4, capsize=2, lw=1, color=COLORS[method], label=LABELS[method])
    ax.set_yticks(y, [condition_label(*condition) for condition in condition_order])
    ax.invert_yaxis()
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_xlabel("Mean normalized optimality gap (95% instance bootstrap interval)")
    ax.grid(axis="x", color="#dddddd", lw=0.7)
    ax.legend(ncol=3, loc="lower right", frameon=False)
    save(fig, out, "figure1_condition_gaps")

    primary = per[(per.family == "path") & (per.n == 12) & (per.k == 6)]
    pivot = primary.pivot(index="instance_id", columns="method", values="mean_gap")
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(pivot))
    for method, marker in (("block_cma", "o"), ("lex_cma", "s")):
        difference = pivot[method] - pivot["key_cma"]
        ax.plot(x, difference, marker=marker, lw=1.2, ms=5,
                color=COLORS[method], label=f"{LABELS[method]} minus Key-CMA")
    ax.axhline(0, color="#222222", lw=0.9)
    ax.set_xticks(x, pivot.index.astype(str))
    ax.set_xlabel("Held-out physical instance ID")
    ax.set_ylabel("Paired mean-gap difference")
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.legend(frameon=False)
    save(fig, out, "figure2_primary_paired_differences")

    diagnostic = pd.read_csv(pilot_dir / "decoder_perturbation_summary.csv")
    diagnostic = diagnostic[(diagnostic.n == 12) & (diagnostic.k == 6) &
                            diagnostic.sigma.isin((1e-6, 1e-3, 0.05))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharex=True)
    for decoder in ("block", "lex", "keys"):
        data = diagnostic[diagnostic.decoder == decoder].sort_values("sigma")
        axes[0].plot(data.sigma, data.mean_membership_distance, marker="o", lw=1.5,
                     color=COLORS[decoder], label=LABELS[decoder])
        axes[1].plot(data.sigma, data.mean_kendall_shared, marker="o", lw=1.5,
                     color=COLORS[decoder], label=LABELS[decoder])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Perturbation sigma")
        ax.set_ylim(-0.02, 0.55)
        ax.grid(color="#dddddd", lw=0.7)
    axes[0].set_ylabel("Mean distance")
    axes[0].set_title("Membership change")
    axes[1].set_title("Shared-item Kendall change")
    axes[1].legend(frameon=False)
    fig.suptitle("Uniform-genotype probes, directed path n=12, k=6", y=1.02, fontsize=11)
    save(fig, out, "figure3_perturbation_scales")

    numerical = pd.read_csv(pilot_dir / "numerical_summary.csv")
    finite = numerical[numerical.ulp_near_float_max.notna()].copy()
    finite["log2_ulp"] = np.log2(finite.ulp_near_float_max)
    status_colors = {"exact endpoint": "#009E73", "changed endpoint": "#E69F00",
                     "out-of-range endpoint": "#D55E00"}
    def status(row):
        if row.endpoint_status == "out_of_range_rank":
            return "out-of-range endpoint"
        if row.endpoint_status == "changed":
            return "changed endpoint"
        return "exact endpoint"
    finite["status_label"] = finite.apply(status, axis=1)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for label, data in finite.groupby("status_label"):
        ax.scatter(data.bit_length, data.log2_ulp, s=34, color=status_colors[label], label=label)
    for row in finite.itertuples():
        if row.n in (20, 50, 100) and row.k in (row.n // 2, row.n):
            ax.annotate(f"{row.n},{row.k}", (row.bit_length, row.log2_ulp),
                        xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.axvline(53, color="#0072B2", ls="--", lw=1, label="binary64 integer threshold")
    ax.set_xlabel("Bit length of maximum rank")
    ax.set_ylabel("log2 ULP near floating maximum rank")
    ax.grid(color="#dddddd", lw=0.7)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.99, 0.02, "n=300,k=150/300 overflow and are omitted from finite ULP axis",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    save(fig, out, "figure4_binary64_spacing")

    traces = pd.read_csv(final_dir / "final_traces.csv")
    trace_per_instance = (traces.groupby(
        ["family", "n", "k", "instance_id", "method", "calls"], as_index=False)
        .agg(mean_gap=("gap", "mean")))
    trace_rows = []
    trace_rng = seeded_rng(91, 2)
    for key, data in trace_per_instance.groupby(["family", "n", "k", "method", "calls"]):
        values = data.mean_gap.to_numpy()
        indices = trace_rng.integers(0, len(values), size=(10_000, len(values)))
        estimates = values[indices].mean(axis=1)
        low, high = np.quantile(estimates, (0.025, 0.975))
        trace_rows.append(dict(zip(("family", "n", "k", "method", "calls"), key),
                               mean_gap=values.mean(), bootstrap_95_low=low,
                               bootstrap_95_high=high))
    trace_summary = pd.DataFrame(trace_rows)
    trace_summary.to_csv(final_dir / "quality_trace_summary.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True)
    for ax, (family, title) in zip(axes, (("path", "Directed path n=12, k=6"),
                                                   ("ktsp", "Rooted k-TSP n=12, k=6"))):
        for method in methods:
            data = trace_summary[(trace_summary.family == family) &
                                 (trace_summary.n == 12) & (trace_summary.k == 6) &
                                 (trace_summary.method == method)].sort_values("calls")
            xvals = data.calls.to_numpy(dtype=float)
            means = data.mean_gap.to_numpy(dtype=float)
            lows = data.bootstrap_95_low.to_numpy(dtype=float)
            highs = data.bootstrap_95_high.to_numpy(dtype=float)
            ax.plot(xvals, means, color=COLORS[method], lw=1.5, marker="o", ms=3,
                    label=LABELS[method])
            ax.fill_between(xvals, lows, highs, color=COLORS[method], alpha=0.10)
        ax.set_xscale("log")
        ax.set_ylabel("Mean best gap")
        ax.set_title(title)
        ax.grid(color="#dddddd", lw=0.7)
    axes[1].set_xlabel("Objective calls (log scale)")
    axes[0].legend(ncol=3, frameon=False)
    save(fig, out, "figure5_quality_traces")

    print(f"wrote 10 figure files to {out}")


if __name__ == "__main__":
    main()
