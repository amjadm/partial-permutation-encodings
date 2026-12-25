import unittest

import numpy as np

from analyze_final import balanced_label_seed_variance


class RelabelingVarianceAnalysisTests(unittest.TestCase):
    def test_balanced_additive_label_and_seed_table_has_zero_residual(self):
        label_effect = np.array([-2.0, 0.5, 1.5])
        seed_effect = np.array([-0.75, 0.25, 2.0])
        table = 4.0 + label_effect[:, None] + seed_effect[None, :]
        ms_label, ms_residual, component = balanced_label_seed_variance(table)
        expected_component = np.var(label_effect, ddof=1)
        self.assertAlmostEqual(ms_residual, 0.0, places=28)
        self.assertAlmostEqual(ms_label / 3, expected_component, places=14)
        self.assertAlmostEqual(component, expected_component, places=14)

    def test_balanced_estimator_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            balanced_label_seed_variance(np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
