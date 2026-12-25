import math
import unittest

import numpy as np

from encoding_eval.encodings import (
    dissertation_rank,
    dissertation_unrank,
    lexicographic_rank,
    minimum_removal_rank,
    minimum_removal_unrank,
)
from encoding_eval.v2_optimizers import _decoder, reflect_unit
from enhancement.source_correspondence import (
    corrected_interval_start_one_based,
    corrected_published_code_one_based,
    interval_maxima_one_based,
    lexicographic_subset_block_one_based,
    minimum_removal_rank_one_based,
)


class PublishedSourceCorrespondenceTests(unittest.TestCase):
    def test_equations_4_to_9_worked_example(self):
        candidate = (4, 6, 2, 3)
        self.assertEqual(interval_maxima_one_based(10, 4),
                         (4, 5, 6, 7, 8, 9, 10))
        self.assertEqual(corrected_interval_start_one_based(6, 4), 120)
        self.assertEqual(lexicographic_subset_block_one_based(candidate), 7)
        self.assertEqual(minimum_removal_rank_one_based(candidate), 16)
        self.assertEqual(corrected_published_code_one_based(candidate, 10), 280)
        # The same labels in the code's zero-based convention.
        self.assertEqual(dissertation_rank((3, 5, 1, 2), 10), 280)
        self.assertEqual(dissertation_unrank(280, 10, 4), (3, 5, 1, 2))

    def test_printed_interval_count_and_first_start_require_corrections(self):
        maxima = interval_maxima_one_based(10, 4)
        self.assertEqual(len(maxima), 10 - 4 + 1)
        self.assertNotEqual(len(maxima), 10 - 4)
        # The factorial ratio printed in Eq. 6 would contain (-1)! here.
        self.assertEqual(corrected_interval_start_one_based(4, 4), 0)
        self.assertEqual(corrected_interval_start_one_based(10, 4),
                         math.perm(9, 4))
        self.assertEqual(math.perm(10, 4) - math.perm(9, 4), 2016)

    def test_figure3_second_displayed_tuple_is_not_the_next_minimum_removal_rank(self):
        objects = (1, 2, 3, 6)
        displayed_second = (2, 1, 3, 6)
        self.assertEqual(minimum_removal_rank(displayed_second), 6)
        self.assertEqual(minimum_removal_unrank(objects, 1), (1, 2, 6, 3))
        self.assertNotEqual(displayed_second,
                            minimum_removal_unrank(objects, 1))

    def test_full_permutation_footnote_differs_from_reconstructed_core(self):
        candidate = (0, 2, 3, 1)
        self.assertEqual(minimum_removal_rank(candidate), 4)
        self.assertEqual(dissertation_rank(candidate, 4), 4)
        self.assertEqual(lexicographic_rank(candidate, 4), 3)

    def test_v2_wrapper_is_zero_based_nearest_even_with_reflection(self):
        rng = np.random.default_rng(1)
        _initial, decode, dimension = _decoder("block", 3, 1, (0,), rng)
        self.assertEqual(dimension, 1)
        self.assertEqual(decode(np.array([0.0])), dissertation_unrank(0, 3, 1))
        self.assertEqual(decode(np.array([1.0])), dissertation_unrank(2, 3, 1))
        # M=3: scaled values 0.5 and 1.5 exercise nearest-even ties.
        self.assertEqual(decode(np.array([0.25])), dissertation_unrank(0, 3, 1))
        self.assertEqual(decode(np.array([0.75])), dissertation_unrank(2, 3, 1))
        np.testing.assert_allclose(reflect_unit(np.array([-0.2, 1.2, 2.2])),
                                   [0.2, 0.8, 0.2])


if __name__ == "__main__":
    unittest.main()
