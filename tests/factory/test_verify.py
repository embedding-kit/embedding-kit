import json
import unittest
import torch
import os
import tempfile
import numpy as np
from embkit.models.vae.net_vae import NetVAE
from embkit.models.vae.rna_vae import RNAVAE
from embkit.models.ffnn import FFNN
from embkit.factory import save, run_model_verification

class TestModelVerification(unittest.TestCase):
    def setUp(self):
        self.features = ["G1", "G2", "G3", "G4"]
        self.latent_groups = {"P1": ["G1", "G2"], "P2": ["G3", "G4"]}
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_net_vae_verification_healthy(self):
        model = NetVAE(features=self.features, latent_groups=self.latent_groups)
        model.history = {"loss": [10.0, 5.0, 2.0]}
        path = os.path.join(self.temp_dir.name, "netvae.model")
        save(model, path)
        
        report = run_model_verification(path)
        self.assertTrue(report["healthy"])
        self.assertEqual(report["model_type"], "NetVAE")
        # NetVAE has no ``latent_dim`` attribute; the factory must fall back to
        # the encoder's declared width so ``model verify --expected-latent-dim`` works.
        self.assertEqual(report["declared_latent_dim"], len(self.latent_groups))

    def test_net_vae_leakage_failure(self):
        model = NetVAE(features=self.features, latent_groups=self.latent_groups)
        # Poison a weight outside the mask
        with torch.no_grad():
            module = model.encoder.net[0]
            mask = module.mask
            # Find a zero in the mask
            idx = (mask == 0).nonzero(as_tuple=True)
            if len(idx[0]) > 0:
                # Add a significant weight where it should be zero
                module.linear.weight[idx[0][0], idx[1][0]] = 1.0

        # In-memory verifier should detect leakage.
        in_memory_report = model.verify_integrity()
        self.assertFalse(in_memory_report["healthy"])
        self.assertTrue(any("leakage" in i.lower() for i in in_memory_report["issues"]))

        # Serialization safety net clamps masked weights before save.
        path = os.path.join(self.temp_dir.name, "leakage.model")
        save(model, path)
        report = run_model_verification(path)
        self.assertTrue(report["healthy"])
        self.assertFalse(any("leakage" in i.lower() for i in report["issues"]))

    def test_corrupt_nan_verification(self):
        model = FFNN(input_dim=4, output_dim=1)
        with torch.no_grad():
            params = list(model.parameters())
            params[0][0] = float('nan')
        
        path = os.path.join(self.temp_dir.name, "nan.model")
        save(model, path)
        
        report = run_model_verification(path)
        self.assertFalse(report["healthy"])
        self.assertTrue(any("NaN" in issue for issue in report["issues"]))

    def test_ffnn_to_dict_is_json_serializable(self):
        # ``to_dict`` used to hand back the live LayerList, which json.dumps rejects
        from embkit.factory.layers import Layer, LayerList
        model = FFNN(input_dim=4, output_dim=2,
                     layers=LayerList(layers=[Layer(8), Layer(6)], output_activation="sigmoid"))
        payload = json.dumps(model.to_dict())
        rebuilt = FFNN.from_dict(json.loads(payload))
        self.assertIsInstance(rebuilt._params["layers"], LayerList)
        self.assertEqual([tuple(p.shape) for p in rebuilt.parameters()],
                         [tuple(p.shape) for p in model.parameters()])
        rebuilt.load_state_dict(model.state_dict())
        x = torch.randn(3, 4)
        self.assertTrue(torch.allclose(model.eval()(x), rebuilt.eval()(x)))
        # a layer-less FFNN must also round-trip
        self.assertIsNone(json.loads(json.dumps(FFNN(input_dim=4, output_dim=2).to_dict()))["layers"])
        self.assertEqual(FFNN.from_dict(FFNN(input_dim=4, output_dim=2).to_dict()).output_dim, 2)

if __name__ == "__main__":
    unittest.main()
