#!/usr/bin/env python3
"""Create compact publication figures from retained Article 01 v2 summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"CMA-ES": "#2f6b9a", "DE": "#d37a27", "PSO": "#3f8f5f",
          "key_cma": "#2f6b9a", "brkga": "#d37a27", "ils": "#6f4c9b"}


def save(fig, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.dpi": 120})

    primary = pd.read_csv(args.run_dir / "primary_contrasts.csv")
    labels = []
    for row in primary.itertuples(index=False):
        domain = "Path" if row.family == "path" else "TSPLIB"
        scalar = "block" if row.contrast.startswith("block") else "lex"
        labels.append(f"{domain} · {row.algorithm.upper()} · {scalar}−key")
    y = np.arange(len(primary))[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for index, row in enumerate(primary.itertuples(index=False)):
        label = row.algorithm.upper() if row.algorithm != "cma" else "CMA-ES"
        ax.errorbar(row.mean_difference, y[index],
                    xerr=[[row.mean_difference-row.bootstrap_95_low],
                          [row.bootstrap_95_high-row.mean_difference]],
                    fmt="o", color=COLORS[label], capsize=3, markersize=5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean normalized objective difference (scalar − random keys)")
    ax.set_title("Primary paired representation contrasts at 5,000 proposals")
    ax.grid(axis="x", alpha=.25)
    save(fig, args.output, "figure_v2_1_primary_effects")

    exploratory = pd.read_csv(args.run_dir / "exploratory_representation_contrasts.csv")
    path = exploratory[(exploratory.family == "path") &
                       (exploratory.contrast.isin(["block_minus_key", "lex_minus_key"]))]
    fig, axes = plt.subplots(1, 3, figsize=(7, 3.5), sharey=True)
    fractions = [0.25, 0.5, 1.0]
    for ax, algorithm in zip(axes, ("cma", "de", "pso")):
        matrix = np.zeros((len(fractions), 4))
        for i, ratio in enumerate(fractions):
            for j, n in enumerate((12, 20, 50, 100)):
                rows = path[(path.algorithm == algorithm) & (path.ratio == ratio) &
                            (path.n == n)]
                matrix[i, j] = rows.mean_difference.mean()
        limit = max(abs(path.mean_difference.min()), abs(path.mean_difference.max()))
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_xticks(range(4), [12, 20, 50, 100])
        ax.set_yticks(range(3), ["25%", "50%", "100%"])
        ax.set_xlabel("n")
        ax.set_title("CMA-ES" if algorithm == "cma" else algorithm.upper())
        for i in range(3):
            for j in range(4):
                ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(matrix[i,j]) > .6*limit else "black",
                        bbox={"facecolor": "white", "alpha": .22, "edgecolor": "none",
                              "pad": .35})
        ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
        ax.grid(which="minor", axis="x", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False)
    axes[0].set_ylabel("Selection fraction")
    fig.colorbar(image, ax=axes, shrink=.82, label="Mean of block−key and lex−key effects")
    fig.suptitle("Generated-path representation effect across scale and fraction", y=1.02)
    save(fig, args.output, "figure_v2_2_scale_fraction")

    long = pd.read_csv(args.run_dir / "long_budget_summary.csv")
    selected = long[long.method.isin(("key_cma", "brkga", "ils"))]
    fig, axes = plt.subplots(3, 2, figsize=(7, 7), sharex=True)
    for row_index, name in enumerate(("eil51", "rd100", "ch150")):
        for column_index, ratio in enumerate((0.5, 1.0)):
            ax = axes[row_index, column_index]
            group = selected[(selected.instance_name == name) & (selected.ratio == ratio)]
            for method, label in (("key_cma", "Key-CMA"), ("brkga", "BRKGA"), ("ils", "ILS")):
                line = group[group.method == method].sort_values("proposals")
                ax.plot(line.proposals, line.mean_best_value, marker="o", ms=3,
                        label=label, color=COLORS[method])
            ax.set_title(f"{name}, {'50%' if ratio == .5 else '100%'}")
            ax.grid(alpha=.2)
            if column_index == 0:
                ax.set_ylabel("Normalized objective")
            if row_index == 2:
                ax.set_xlabel("Scored proposals")
    axes[0, 1].legend(frameon=False)
    fig.suptitle("Predetermined longer-budget trajectories", y=.995)
    save(fig, args.output, "figure_v2_3_long_budget")

    summary = pd.read_csv(args.run_dir / "condition_method_summary.csv")
    diagnostics = (summary.groupby("method", as_index=False)
                   .agg(mean_duplicate_rate=("mean_duplicate_tuple_rate", "mean"),
                        mean_elapsed_seconds=("mean_elapsed_seconds", "mean"),
                        mean_rank=("mean_instance_rank", "mean"))
                   .sort_values("mean_rank"))
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.3), sharey=True)
    y = np.arange(len(diagnostics))
    axes[0].barh(y, diagnostics.mean_duplicate_rate, color="#6b93b5")
    axes[0].set_xlabel("Mean duplicate-tuple fraction")
    axes[1].barh(y, diagnostics.mean_elapsed_seconds, color="#c98645")
    axes[1].set_xlabel("Mean seconds to 5,000 proposals")
    pretty = {"ils": "ILS", "brkga": "BRKGA", "key_cma": "Key-CMA",
              "key_pso": "Key-PSO", "key_de": "Key-DE", "lex_cma": "Lex-CMA",
              "block_cma": "Block-CMA", "block_pso": "Block-PSO",
              "lex_pso": "Lex-PSO", "lex_de": "Lex-DE", "block_de": "Block-DE"}
    axes[0].set_yticks(y, [pretty[item] for item in diagnostics.method])
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Duplicate and runtime diagnostics across 15 conditions")
    save(fig, args.output, "figure_v2_4_runtime_duplicates")


if __name__ == "__main__":
    main()
