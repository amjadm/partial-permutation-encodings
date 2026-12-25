import itertools
import math
import random
import unittest

from encoding_eval import (
    ObjectRelabeling,
    dissertation_rank,
    dissertation_unrank,
    lexicographic_rank,
    lexicographic_unrank,
    minimum_removal_rank,
    minimum_removal_unrank,
    partial_permutation_count,
    random_keys_decode,
)


def oracle_minimum_removal_rank(candidate):
    # Independent literal implementation of the dissertation's five steps.
    work = list(candidate)
    digits = []
    while work:
        least = sorted(work)[0]
        for position, value in enumerate(work):
            if value == least:
                digits.append(position)
                del work[position]
                break
    return sum(digit * math.factorial(len(digits) - i - 1)
               for i, digit in enumerate(digits))


def dissertation_oracle(n, k):
    tuples = itertools.permutations(range(n), k)
    return sorted(
        tuples,
        key=lambda candidate: (
            max(candidate),
            tuple(sorted(candidate)),
            oracle_minimum_removal_rank(candidate),
        ),
    )


class DissertationEncodingTests(unittest.TestCase):
    def test_published_examples_under_explicit_indexing(self):
        self.assertEqual(minimum_removal_rank((4, 5, 2, 3)), 16)
        self.assertEqual(minimum_removal_unrank((2, 3, 4, 5), 16), (4, 5, 2, 3))
        # Figure 9-9's one-based (4,6,2,3) becomes this 0-based candidate.
        self.assertEqual(dissertation_rank((3, 5, 1, 2), 6), 280)
        self.assertEqual(dissertation_unrank(280, 6, 4), (3, 5, 1, 2))

    def test_exhaustive_independent_enumeration_oracle_n_up_to_7(self):
        for n in range(1, 8):
            for k in range(1, n + 1):
                expected = dissertation_oracle(n, k)
                self.assertEqual(len(expected), math.perm(n, k))
                for rank, candidate in enumerate(expected):
                    with self.subTest(n=n, k=k, rank=rank):
                        self.assertEqual(dissertation_rank(candidate, n), rank)
                        self.assertEqual(dissertation_unrank(rank, n, k), candidate)

    def test_all_interval_and_block_boundaries(self):
        for n in range(1, 8):
            for k in range(1, n + 1):
                block_size = math.factorial(k)
                for maximum in range(k - 1, n):
                    start = partial_permutation_count(maximum, k)
                    end = partial_permutation_count(maximum + 1, k) - 1
                    self.assertEqual(max(dissertation_unrank(start, n, k)), maximum)
                    self.assertEqual(max(dissertation_unrank(end, n, k)), maximum)
                    blocks = math.comb(maximum, k - 1)
                    for block in range(blocks):
                        block_start = start + block * block_size
                        block_end = block_start + block_size - 1
                        first = dissertation_unrank(block_start, n, k)
                        last = dissertation_unrank(block_end, n, k)
                        self.assertEqual(set(first), set(last))
                        self.assertEqual(dissertation_rank(first, n), block_start)
                        self.assertEqual(dissertation_rank(last, n), block_end)


class LexicographicEncodingTests(unittest.TestCase):
    def test_exhaustive_builtin_tuple_oracle_n_up_to_7(self):
        for n in range(1, 8):
            for k in range(1, n + 1):
                expected = list(itertools.permutations(range(n), k))
                self.assertEqual(expected, sorted(expected))
                for rank, candidate in enumerate(expected):
                    with self.subTest(n=n, k=k, rank=rank):
                        self.assertEqual(lexicographic_rank(candidate, n), rank)
                        self.assertEqual(lexicographic_unrank(rank, n, k), candidate)

    def test_boundaries_and_special_lengths(self):
        for n in range(1, 30):
            for k in {1, n}:
                total = math.perm(n, k)
                first = tuple(range(k))
                self.assertEqual(lexicographic_unrank(0, n, k), first)
                self.assertEqual(lexicographic_rank(first, n), 0)
                last = lexicographic_unrank(total - 1, n, k)
                self.assertEqual(lexicographic_rank(last, n), total - 1)


class ArbitraryPrecisionTests(unittest.TestCase):
    def test_large_integer_roundtrips(self):
        rng = random.Random(94731)
        for n, k in ((80, 37), (100, 100), (200, 3)):
            total = math.perm(n, k)
            ranks = [0, 1, total // 3, total // 2, total - 2, total - 1]
            ranks.extend(rng.randrange(total) for _ in range(10))
            for rank in ranks:
                with self.subTest(encoding="dissertation", n=n, k=k, rank=rank):
                    candidate = dissertation_unrank(rank, n, k)
                    self.assertEqual(dissertation_rank(candidate, n), rank)
                with self.subTest(encoding="lexicographic", n=n, k=k, rank=rank):
                    candidate = lexicographic_unrank(rank, n, k)
                    self.assertEqual(lexicographic_rank(candidate, n), rank)


class RandomKeysTests(unittest.TestCase):
    def test_selection_and_stable_object_index_ties(self):
        self.assertEqual(random_keys_decode((0.4, -1.0, 0.2, 0.3), 3), (1, 2, 3))
        self.assertEqual(random_keys_decode((0.5, 0.1, 0.1, 0.1, 0.7), 4), (1, 2, 3, 0))
        self.assertEqual(random_keys_decode((2, 2, 2), 3), (0, 1, 2))


class RelabelingTests(unittest.TestCase):
    def test_candidate_and_physical_data_correspondence(self):
        physical_values = (11, 23, 37, 41, 59, 61)
        relabeling = ObjectRelabeling((4, 0, 5, 2, 1, 3))
        old_candidate = (5, 1, 3, 0)
        new_candidate = relabeling.candidate_to_new(old_candidate)
        new_values = relabeling.data_to_new(physical_values)
        self.assertEqual(relabeling.candidate_to_old(new_candidate), old_candidate)
        self.assertEqual(
            tuple(new_values[new_id] for new_id in new_candidate),
            tuple(physical_values[old_id] for old_id in old_candidate),
        )
        # Order-sensitive objective is preserved after consistent relabeling.
        def path_score(candidate, values):
            return sum((i + 1) * values[obj] for i, obj in enumerate(candidate))
        self.assertEqual(path_score(old_candidate, physical_values),
                         path_score(new_candidate, new_values))

    def test_relabeling_validation(self):
        for bad in ((), (0, 0), (1, 2), (False,)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ObjectRelabeling(bad)


class ValidationTests(unittest.TestCase):
    def test_invalid_n_k_and_counts(self):
        for args in ((0, 1), (2, 0), (2, 3), (True, 1), (2, 1.0)):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                lexicographic_unrank(0, *args)
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                dissertation_unrank(0, *args)
        self.assertEqual(partial_permutation_count(2, 3), 0)
        for args in ((-1, 0), (1, -1), (True, 1)):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                partial_permutation_count(*args)

    def test_invalid_ranks(self):
        for unranker in (lexicographic_unrank, dissertation_unrank):
            for rank in (-1, math.perm(5, 3), 1.5, True):
                with self.subTest(unranker=unranker.__name__, rank=rank), self.assertRaises((TypeError, ValueError)):
                    unranker(rank, 5, 3)
        for rank in (-1, 6, 1.5, True):
            with self.subTest(rank=rank), self.assertRaises((TypeError, ValueError)):
                minimum_removal_unrank((1, 2, 3), rank)

    def test_invalid_candidates(self):
        invalid = ((), (0, 0), (-1,), (3,), (False,))
        for ranker in (lexicographic_rank, dissertation_rank):
            for candidate in invalid:
                with self.subTest(ranker=ranker.__name__, candidate=candidate), self.assertRaises((TypeError, ValueError)):
                    ranker(candidate, 3)
        for candidate in ((), (1, 1)):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                minimum_removal_rank(candidate)

    def test_invalid_random_keys(self):
        for keys, k in (((), 1), ((1.0,), 0), ((1.0,), 2), ((float("nan"),), 1),
                        ((float("inf"),), 1), (("x",), 1), ((True,), 1)):
            with self.subTest(keys=keys, k=k), self.assertRaises((TypeError, ValueError)):
                random_keys_decode(keys, k)


if __name__ == "__main__":
    unittest.main()
