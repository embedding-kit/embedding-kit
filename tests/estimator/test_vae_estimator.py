"""Unit tests for ``embkit.estimator.vae_estimator.VAEEstimator``."""

import unittest

import numpy as np
import pandas as pd

from embkit.estimator.vae_estimator import VAEEstimator
from embkit.models.vae.vae import BaseVAE


class TestVAEEstimator(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame(
            rng.uniform(size=(12, 6)).astype(np.float32),
            columns=[f"G{i}" for i in range(6)],
            index=[f"s{i}" for i in range(12)],
        )

    def test_fit_builds_a_usable_model(self):
        # ``fit`` used to build ``VAE(features=..., latent_dim=...)``, a container that
        # ignores those kwargs and leaves the estimator with a model that cannot encode
        est = VAEEstimator(latent_dim=3, epochs=1, batch_size=6, device="cpu")
        est.fit(self.df)
        self.assertIsInstance(est.model, BaseVAE)
        self.assertEqual(len(est.history["loss"]), 1)
        self.assertGreater(len(list(est.model.parameters())), 0)

    def test_score_after_fit(self):
        est = VAEEstimator(latent_dim=3, epochs=1, batch_size=6, device="cpu")
        with self.assertRaises(RuntimeError):
            est.score(self.df)
        est.fit(self.df)
        self.assertTrue(np.isfinite(est.score(self.df)))

    def test_get_params_round_trip(self):
        # sklearn's BaseEstimator requires the constructor args to be plain attributes
        from sklearn.base import clone
        est = VAEEstimator(latent_dim=7, epochs=3)
        self.assertEqual(est.get_params()["latent_dim"], 7)
        self.assertEqual(clone(est).get_params()["epochs"], 3)


if __name__ == "__main__":
    unittest.main()
