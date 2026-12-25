"""Executable correspondence checks for AbuHassan et al. (2022), Eqs. 4--9.

The paper uses one-based object labels in its partial-permutation example.  The
historical equations need explicit boundary conventions; these helpers state
the corrected integer core without changing the frozen v1/v2 implementation.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial, perm
from typing import Sequence


def interval_maxima_one_based(n: int, k: int) -> tuple[int, ...]:
    """All attainable maximum labels for k selections from labels 1..n."""
    if not 1 <= k <= n:
        raise ValueError("require 1 <= k <= n")
    return tuple(range(k, n + 1))


def corrected_interval_start_one_based(maximum: int, k: int) -> int:
    """Return P(maximum-1,k), taking the first interval start as zero."""
    if k < 1 or maximum < k:
        raise ValueError("require maximum >= k >= 1")
    return perm(maximum - 1, k)


def minimum_removal_rank_one_based(candidate: Sequence[int]) -> int:
    """Apply the paper's literal smallest-item removal procedure."""
    remaining = list(candidate)
    if not remaining or len(set(remaining)) != len(remaining):
        raise ValueError("candidate must contain distinct labels")
    rank = 0
    while remaining:
        position = remaining.index(min(remaining))
        rank += position * factorial(len(remaining) - 1)
        remaining.pop(position)
    return rank


def lexicographic_subset_block_one_based(candidate: Sequence[int]) -> int:
    """Return the one-based subset block used by the worked example."""
    values = tuple(candidate)
    if not values or len(set(values)) != len(values):
        raise ValueError("candidate must contain distinct labels")
    maximum = max(values)
    subset = tuple(sorted(value for value in values if value != maximum))
    blocks = combinations(range(1, maximum), len(values) - 1)
    for number, block in enumerate(blocks, start=1):
        if block == subset:
            return number
    raise AssertionError("subset block was not found")


def corrected_published_code_one_based(candidate: Sequence[int], n: int) -> int:
    """Reconstruct Eq. 9 with corrected interval and block conventions."""
    values = tuple(candidate)
    if (not values or len(set(values)) != len(values) or
            any(value < 1 or value > n for value in values)):
        raise ValueError("candidate must use distinct one-based labels in 1..n")
    k = len(values)
    maximum = max(values)
    start = corrected_interval_start_one_based(maximum, k)
    block = lexicographic_subset_block_one_based(values)
    return start + (block - 1) * factorial(k) + minimum_removal_rank_one_based(values)
