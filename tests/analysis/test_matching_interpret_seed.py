"""Unit tests for ``embkit.matching``, ``embkit.interpret`` and ``embkit.utilities.seed``."""

import random
import unittest

import numpy as np
import torch

from embkit.interpret import integrated_gradients
from embkit.matching import bipartite_match, mnn_anchors
from embkit.utilities import set_seed


class TestBipartiteMatch(unittest.TestCase):
    def test_recovers_permutation(self):
        rng = np.random.default_rng(0)
        XA = rng.normal(size=(20, 3))
        perm = rng.permutation(20)
        XB = XA[perm] + 0.001
        ia, ib = bipartite_match(XA, XB)
        self.assertTrue(np.array_equal(perm[ib], ia))

    def test_subsampling(self):
        rng = np.random.default_rng(0)
        ia, ib = bipartite_match(rng.normal(size=(30, 2)), rng.normal(size=(25, 2)), max_samples=10)
        self.assertEqual(len(ia), 10)
        self.assertEqual(len(set(ia.tolist())), 10)


class TestMNNAnchors(unittest.TestCase):
    def test_paired_points_are_anchors(self):
        rng = np.random.default_rng(1)
        XA = rng.normal(size=(15, 2)) * 10
        ia, ib = mnn_anchors(XA, XA + 0.001, k=1)
        self.assertTrue(np.array_equal(ia, ib))
        self.assertEqual(len(ia), 15)

    def test_only_mutual_pairs_kept(self):
        XA = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
        XB = np.array([[100.0, 0.0], [10.0, 0.0]])
        # every A point's nearest B is [10, 0], whose nearest A is [0.2, 0]: one mutual pair
        ia, ib = mnn_anchors(XA, XB, k=1)
        self.assertEqual((ia.tolist(), ib.tolist()), ([2], [1]))

    def test_larger_k_adds_anchors(self):
        rng = np.random.default_rng(2)
        XA, XB = rng.normal(size=(20, 2)), rng.normal(size=(20, 2))
        self.assertGreaterEqual(len(mnn_anchors(XA, XB, k=5)[0]), len(mnn_anchors(XA, XB, k=1)[0]))


class TestIntegratedGradients(unittest.TestCase):
    def test_linear_model_is_exact(self):
        w = torch.tensor([1.0, -2.0, 0.5])
        x = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.0, -1.0]])
        attr = integrated_gradients(lambda z: z @ w, x, steps=8)
        self.assertTrue(torch.allclose(attr, x * w))

    def test_completeness_with_baseline(self):
        torch.manual_seed(0)
        W = torch.randn(4, 1)
        f = lambda z: torch.tanh(z @ W).squeeze(-1)
        x, base = torch.randn(3, 4), torch.randn(3, 4)
        attr = integrated_gradients(f, x, baseline=base, steps=256)
        self.assertTrue(torch.allclose(attr.sum(1), f(x) - f(base), atol=1e-2))

    def test_scalar_output(self):
        attr = integrated_gradients(lambda z: (z ** 2).sum(), torch.ones(2, 2), steps=4)
        self.assertEqual(attr.shape, (2, 2))

    def test_completeness_nonlinear_low_steps(self):
        # f(v) = sum(v**3) from a zero baseline has exact IG x**3, so the attributions
        # must sum to f(x) - f(0). A rectangle rule normalized by `steps` overshoots by
        # ~1/(2*steps) and never converges as fast as the trapezoid rule's O(1/steps**2),
        # so the error must shrink ~4x each time `steps` doubles.
        x = torch.tensor([[1.0, -0.5, 2.0], [0.25, 1.5, -1.0]])
        f = lambda z: (z ** 3).sum()
        exact = (x ** 3).sum(dim=1)
        errors = []
        for steps in (8, 16, 32, 64):
            attr = integrated_gradients(f, x, steps=steps)
            errors.append(float((attr.sum(dim=1) - exact).abs().max()))
        self.assertLess(errors[-1], 2e-3)
        for prev, nxt in zip(errors, errors[1:]):
            self.assertLess(nxt, prev, msg="completeness error is not converging")
        # second-order convergence: doubling `steps` cuts the error by ~4x. A `steps`
        # normalization would only halve the error, leaving a ~1/(2*steps) bias.
        for prev, nxt in zip(errors, errors[1:]):
            self.assertGreater(prev / nxt, 3.0, msg="completeness error is not second-order")

    def test_steps_below_two_rejected(self):
        with self.assertRaises(ValueError):
            integrated_gradients(lambda z: z.sum(), torch.ones(2, 2), steps=1)


class TestSetSeed(unittest.TestCase):
    def test_reproducible(self):
        set_seed(123)
        a = (random.random(), np.random.rand(), torch.rand(1).item())
        set_seed(123, deterministic=True)
        b = (random.random(), np.random.rand(), torch.rand(1).item())
        self.assertEqual(a, b)
        self.assertTrue(torch.backends.cudnn.deterministic)
        torch.backends.cudnn.deterministic = False



class TestReducedPrecisionInputs(unittest.TestCase):
    """bfloat16 tensors are accepted (review: library dtype convention)."""

    def test_matching_bf16(self):
        rng = np.random.default_rng(0)
        XA = rng.normal(size=(30, 4))
        perm = rng.permutation(30)
        XB = XA[perm]
        a, b = bipartite_match(torch.tensor(XA).to(torch.bfloat16), torch.tensor(XB).to(torch.bfloat16))
        np.testing.assert_array_equal(perm[b], a)
        ia, ib = mnn_anchors(torch.tensor(XA).to(torch.bfloat16), torch.tensor(XB).to(torch.bfloat16), k=1)
        self.assertGreater(len(ia), 0)

    def test_integrated_gradients_bf16(self):
        w = torch.tensor([1.0, -2.0, 0.5])
        x = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
        f = lambda z: z @ w.to(z.dtype)
        attr = integrated_gradients(f, x.to(torch.bfloat16), steps=16)
        self.assertEqual(attr.dtype, torch.bfloat16)
        # linear model: attribution is exactly x * w; bf16 keeps ~3 significant digits
        torch.testing.assert_close(attr.float(), x * w, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
