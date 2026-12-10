"""Unit tests for ``embkit.metrics.distance``."""

import unittest

import numpy as np

from embkit.metrics import rmsd, eucpair, mhat


class TestRMSD(unittest.TestCase):
    def test_identical_arrays(self):
        P = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.assertAlmostEqual(rmsd(P, P), 0.0)

    def test_known_value(self):
        P = np.array([0.0, 0.0])
        Q = np.array([3.0, 4.0])
        # sqrt(mean([9, 16])) = sqrt(12.5)
        self.assertAlmostEqual(rmsd(P, Q), np.sqrt(12.5))


class TestEucPair(unittest.TestCase):
    def test_mean_pairwise_distance(self):
        v1 = [np.array([0.0, 0.0]), np.array([0.0, 0.0])]
        v2 = [np.array([3.0, 4.0]), np.array([0.0, 0.0])]
        # (5 + 0) / 2
        self.assertAlmostEqual(eucpair(v1, v2), 2.5)

    def test_mismatched_length_raises(self):
        with self.assertRaises(ValueError):
            eucpair([np.array([0.0])], [np.array([0.0]), np.array([1.0])])


class TestMhat(unittest.TestCase):
    def test_manhattan_distance(self):
        self.assertAlmostEqual(mhat(np.array([1, 2, 3]), np.array([4, 5, 6])), 9.0)


if __name__ == '__main__':
    unittest.main()