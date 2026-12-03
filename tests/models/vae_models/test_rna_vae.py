import unittest

import numpy as np
import pandas as pd
import torch

from embkit import optimize
from embkit.models.vae.rna_vae import RNAVAE


class TestRNAVAE(unittest.TestCase):
    def test_fit_smoke(self):
        df = pd.DataFrame(
            np.random.rand(8, 6).astype(np.float32),
            columns=[f"G{i}" for i in range(6)],
        )

        model = RNAVAE(features=list(df.columns), latent_dim=3)
        history = optimize.fit_vae(
            model,
            df,
            epochs=1,
            batch_size=4,
            # kappa=1.0,
            # early_stopping_patience=2,
            device=torch.device("cpu"),
            progress=False,
        )

        self.assertIn("loss", history)
        self.assertGreaterEqual(len(history["loss"]), 1)
        self.assertEqual(model.latent_dim, 3)

    def test_no_dead_latent_heads(self):
        # the parent Encoder builds z_mean/z_log_var Linear heads that this subclass
        # replaces; the leftovers used to sit in the state_dict and the weight audit
        model = RNAVAE(features=[f"G{i}" for i in range(6)], latent_dim=3)
        names = [n for n, _ in model.named_parameters()]
        self.assertFalse([n for n in names if n.startswith("encoder.z_mean.") or n.startswith("encoder.z_log_var.")])
        self.assertTrue(any(n.startswith("encoder.z_mean_linear") for n in names))

    def test_latent_heads_use_xavier_init(self):
        # the reference architecture initializes the latent heads with xavier_uniform
        # and zero biases; without the explicit init call they kept torch's defaults
        model = RNAVAE(features=[f"G{i}" for i in range(6)], latent_dim=3)
        for name in ("z_mean_linear", "z_log_var_linear"):
            head = getattr(model.encoder, name)
            self.assertTrue(torch.all(head.bias == 0), msg=f"{name} bias not zeroed")
            bound = (6.0 / (head.weight.shape[0] + head.weight.shape[1])) ** 0.5
            self.assertTrue(head.weight.abs().max() <= bound + 1e-6, msg=f"{name} not xavier")

    def test_mu_is_non_negative(self):
        model = RNAVAE(features=[f"G{i}" for i in range(6)], latent_dim=3).eval()
        with torch.no_grad():
            out = model.encoder(torch.rand(4, 6))
        self.assertTrue((out.mu >= 0).all())


if __name__ == "__main__":
    unittest.main()
