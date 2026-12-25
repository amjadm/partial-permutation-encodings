"""Exact mappings between ranks, random keys, and partial permutations.

Object identifiers and integer ranks are 0-based throughout this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, factorial, isfinite, perm
from numbers import Integral, Real
from typing import Sequence, TypeVar


T = TypeVar("T")


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _validate_n_k(n: int, k: int) -> tuple[int, int]:
    n = _require_int("n", n)
    k = _require_int("k", k)
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 1 <= k <= n:
        raise ValueError("k must satisfy 1 <= k <= n")
    return n, k


def _validate_candidate(candidate: Sequence[int], n: int) -> tuple[int, ...]:
    try:
        values = tuple(candidate)
    except TypeError as exc:
        raise TypeError("candidate must be an iterable of integer object IDs") from exc
    if not values:
        raise ValueError("candidate must contain at least one object")
    normalized = tuple(_require_int("candidate object", value) for value in values)
    if any(value < 0 or value >= n for value in normalized):
        raise ValueError("candidate objects must be in the 0-based range [0, n)")
    if len(set(normalized)) != len(normalized):
        raise ValueError("candidate objects must be distinct")
    if len(normalized) > n:
        raise ValueError("candidate length cannot exceed n")
    return normalized


def partial_permutation_count(n: int, k: int) -> int:
    """Return P(n,k), with the reconstruction's P(n,k)=0 convention for n<k."""
    n = _require_int("n", n)
    k = _require_int("k", k)
    if n < 0 or k < 0:
        raise ValueError("n and k must be nonnegative")
    return 0 if n < k else perm(n, k)


def minimum_removal_rank(candidate: Sequence[int]) -> int:
    """Rank a permutation by successively removing its smallest object.

    At each step, the digit is the smallest remaining object's current position.
    The digit is weighted by `(remaining_length - 1)!`.
    """
    try:
        remaining = list(candidate)
    except TypeError as exc:
        raise TypeError("candidate must be an iterable") from exc
    if not remaining:
        raise ValueError("candidate must not be empty")
    if len(set(remaining)) != len(remaining):
        raise ValueError("candidate objects must be distinct")

    rank = 0
    while remaining:
        smallest = min(remaining)
        position = remaining.index(smallest)
        rank += position * factorial(len(remaining) - 1)
        remaining.pop(position)
    return rank


def minimum_removal_unrank(objects: Sequence[int], rank: int) -> tuple[int, ...]:
    """Invert :func:`minimum_removal_rank` for a specified object set."""
    try:
        ordered_objects = tuple(sorted(objects))
    except TypeError as exc:
        raise TypeError("objects must be a sortable iterable") from exc
    if not ordered_objects:
        raise ValueError("objects must not be empty")
    if len(set(ordered_objects)) != len(ordered_objects):
        raise ValueError("objects must be distinct")
    rank = _require_int("rank", rank)
    total = factorial(len(ordered_objects))
    if not 0 <= rank < total:
        raise ValueError(f"rank must be in [0, {total})")

    digits: list[int] = []
    remainder = rank
    for remaining_length in range(len(ordered_objects), 0, -1):
        weight = factorial(remaining_length - 1)
        digit, remainder = divmod(remainder, weight)
        digits.append(digit)

    candidate: list[int] = []
    for value, position in zip(reversed(ordered_objects), reversed(digits)):
        candidate.insert(position, value)
    return tuple(candidate)


def _combination_lex_rank(combination: Sequence[int], n: int) -> int:
    """Rank a sorted r-combination of range(n) in lexicographic order."""
    values = tuple(combination)
    r = len(values)
    rank = 0
    lower = 0
    for index, value in enumerate(values):
        for skipped in range(lower, value):
            rank += comb(n - skipped - 1, r - index - 1)
        lower = value + 1
    return rank


def _combination_lex_unrank(n: int, r: int, rank: int) -> tuple[int, ...]:
    """Unrank a lexicographically ordered r-combination of range(n)."""
    total = comb(n, r)
    if not 0 <= rank < total:
        raise ValueError(f"combination rank must be in [0, {total})")
    result: list[int] = []
    lower = 0
    for index in range(r):
        for value in range(lower, n):
            count = comb(n - value - 1, r - index - 1)
            if rank < count:
                result.append(value)
                lower = value + 1
                break
            rank -= count
    return tuple(result)


def dissertation_rank(candidate: Sequence[int], n: int) -> int:
    """Rank using the reconstructed dissertation interval-and-block mapping."""
    n = _require_int("n", n)
    if n < 1:
        raise ValueError("n must be at least 1")
    values = _validate_candidate(candidate, n)
    k = len(values)
    maximum = max(values)
    subset_without_maximum = tuple(value for value in sorted(values) if value != maximum)
    interval_start = partial_permutation_count(maximum, k)
    block = _combination_lex_rank(subset_without_maximum, maximum)
    return interval_start + block * factorial(k) + minimum_removal_rank(values)


def dissertation_unrank(rank: int, n: int, k: int) -> tuple[int, ...]:
    """Invert :func:`dissertation_rank` exactly using arbitrary-precision integers."""
    n, k = _validate_n_k(n, k)
    rank = _require_int("rank", rank)
    total = perm(n, k)
    if not 0 <= rank < total:
        raise ValueError(f"rank must be in [0, {total})")

    low = k - 1
    high = n - 1
    while low < high:
        middle = (low + high) // 2
        if rank < partial_permutation_count(middle + 1, k):
            high = middle
        else:
            low = middle + 1
    maximum = low

    offset = rank - partial_permutation_count(maximum, k)
    block, within_block = divmod(offset, factorial(k))
    subset = _combination_lex_unrank(maximum, k - 1, block) + (maximum,)
    return minimum_removal_unrank(subset, within_block)


def lexicographic_rank(candidate: Sequence[int], n: int) -> int:
    """Rank a partial permutation in ordinary tuple lexicographic order."""
    n = _require_int("n", n)
    if n < 1:
        raise ValueError("n must be at least 1")
    values = _validate_candidate(candidate, n)
    k = len(values)
    available = list(range(n))
    rank = 0
    for index, value in enumerate(values):
        digit = available.index(value)
        rank += digit * perm(n - index - 1, k - index - 1)
        available.pop(digit)
    return rank


def lexicographic_unrank(rank: int, n: int, k: int) -> tuple[int, ...]:
    """Invert :func:`lexicographic_rank` exactly."""
    n, k = _validate_n_k(n, k)
    rank = _require_int("rank", rank)
    total = perm(n, k)
    if not 0 <= rank < total:
        raise ValueError(f"rank must be in [0, {total})")

    available = list(range(n))
    candidate: list[int] = []
    remainder = rank
    for index in range(k):
        weight = perm(n - index - 1, k - index - 1)
        digit, remainder = divmod(remainder, weight)
        candidate.append(available.pop(digit))
    return tuple(candidate)


def random_keys_decode(keys: Sequence[Real], k: int) -> tuple[int, ...]:
    """Return the first k object IDs after a stable ascending key sort.

    Object IDs are their 0-based positions in ``keys``. Equal keys retain that
    object-index order. Keys must be finite real numbers.
    """
    try:
        values = tuple(keys)
    except TypeError as exc:
        raise TypeError("keys must be an iterable of finite real numbers") from exc
    n = len(values)
    n, k = _validate_n_k(n, k)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("keys must contain finite real numbers")
        if not isfinite(value):
            raise ValueError("keys must contain finite real numbers")
    return tuple(sorted(range(n), key=values.__getitem__)[:k])


@dataclass(frozen=True)
class ObjectRelabeling:
    """A consistent relabeling with explicit physical-object correspondence.

    ``new_to_old[new_id]`` identifies the old (physical) object represented by
    ``new_id``. Object-indexed data and candidates can then be transformed in
    both directions without changing the underlying problem instance.
    """

    new_to_old: tuple[int, ...]

    def __post_init__(self) -> None:
        normalized = tuple(self.new_to_old)
        n = len(normalized)
        if n < 1 or any(isinstance(x, bool) or not isinstance(x, Integral) for x in normalized):
            raise ValueError("new_to_old must be a nonempty permutation of 0, ..., n-1")
        normalized = tuple(int(x) for x in normalized)
        if sorted(normalized) != list(range(n)):
            raise ValueError("new_to_old must be a nonempty permutation of 0, ..., n-1")
        object.__setattr__(self, "new_to_old", normalized)

    @property
    def old_to_new(self) -> tuple[int, ...]:
        inverse = [0] * len(self.new_to_old)
        for new_id, old_id in enumerate(self.new_to_old):
            inverse[old_id] = new_id
        return tuple(inverse)

    def candidate_to_new(self, old_candidate: Sequence[int]) -> tuple[int, ...]:
        candidate = _validate_candidate(old_candidate, len(self.new_to_old))
        inverse = self.old_to_new
        return tuple(inverse[old_id] for old_id in candidate)

    def candidate_to_old(self, new_candidate: Sequence[int]) -> tuple[int, ...]:
        candidate = _validate_candidate(new_candidate, len(self.new_to_old))
        return tuple(self.new_to_old[new_id] for new_id in candidate)

    def data_to_new(self, old_data: Sequence[T]) -> tuple[T, ...]:
        values = tuple(old_data)
        if len(values) != len(self.new_to_old):
            raise ValueError("object-indexed data length must match the relabeling")
        return tuple(values[old_id] for old_id in self.new_to_old)

