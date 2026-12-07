import json
import unittest
import torch
import os
import tempfile
import numpy as np
from embkit.models.vae.vae import VAE
from embkit.models.vae.encoder import Encoder
from embkit.models.vae.decoder import Decoder
from embkit.constraints import PathwayConstraintInfo
from embkit.factory.layers import Layer, LayerList
from embkit.models.ffnn import FFNN
from embkit.factory import save, run_model_verification
from embkit.modules import MaskedLinear

class TestModelVerification(unittest.TestCase):
    def setUp(self):
        self.features = ["G1", "G2", "G3", "G4"]
        self.latent_groups = {"P1": ["G1", "G2"], "P2": ["G3", "G4"]}
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _masked_vae(self):
        """A plain VAE whose encoder/decoder projections are pathway-masked."""
        enc_constraint = PathwayConstraintInfo("features-to-group", self.latent_groups,
                                               feature_index=self.features,
                                               group_index=list(self.latent_groups))
        dec_constraint = PathwayConstraintInfo("group-to-features", self.latent_groups,
                                               feature_index=self.features,
                                               group_index=list(self.latent_groups))
        encoder = Encoder(feature_dim=len(self.features), latent_dim=len(self.latent_groups),
                          layers=LayerList([Layer(len(self.latent_groups), op="masked_linear",
                                                  constraint=enc_constraint)]))
        decoder = Decoder(feature_dim=len(self.features), latent_dim=len(self.latent_groups),
                          layers=LayerList([Layer(len(self.features), op="masked_linear",
                                                  activation="none",
                                                  constraint=dec_constraint)]))
        return VAE(encoder=encoder, decoder=decoder)

    def test_masked_vae_verification_healthy(self):
        model = self._masked_vae()
        path = os.path.join(self.temp_dir.name, "masked_vae.model")
        save(model, path)

        report = run_model_verification(path)
        self.assertTrue(report["healthy"], msg=str(report["issues"]))
        self.assertEqual(report["model_type"], "VAE")
        self.assertEqual(report["features_count"], len(self.features))
        self.assertEqual(report["declared_latent_dim"], len(self.latent_groups))
        # Masked layers are audited for sparsity even after a save/load round trip.
        self.assertIn("sparsity_audit", report)
        self.assertTrue(all(layer["is_healthy"] for layer in report["sparsity_audit"]))

    def test_masked_layer_leakage_failure(self):
        model = self._masked_vae()
        # Poison a weight outside the mask
        with torch.no_grad():
            module = next(m for m in model.encoder.net if hasattr(m, "mask"))
            idx = (module.mask == 0).nonzero(as_tuple=True)
            self.assertTrue(len(idx[0]) > 0, "expected a masked-out weight position")
            module.linear.weight[idx[0][0], idx[1][0]] = 1.0

        # In-memory verifier should detect leakage.
        in_memory_report = model.verify_integrity()
        self.assertFalse(in_memory_report["healthy"])
        self.assertTrue(any("leakage" in i.lower() for i in in_memory_report["issues"]))

        # Serialization safety net clamps masked weights before save.
        path = os.path.join(self.temp_dir.name, "leakage.model")
        save(model, path)
        report = run_model_verification(path)
        self.assertTrue(report["healthy"], msg=str(report["issues"]))
        self.assertFalse(any("leakage" in i.lower() for i in report["issues"]))

    def test_constructed_masked_layer_verification_is_read_only(self):
        mask = torch.tensor([[1., 0.], [0., 1.]])
        layer = MaskedLinear(2, 2, mask=mask)
        model = VAE(encoder=torch.nn.Sequential(layer))
        before = layer.linear.weight.detach().clone()
        report = model.verify_integrity()
        self.assertTrue(report["healthy"], msg=str(report["issues"]))
        self.assertTrue(torch.equal(before, layer.linear.weight))
        with torch.no_grad():
            layer.linear.weight[0, 1] = 1.
        before = layer.linear.weight.detach().clone()
        report = model.verify_integrity()
        self.assertFalse(report["healthy"])
        self.assertTrue(any("leakage" in issue.lower() for issue in report["issues"]))
        self.assertTrue(torch.equal(before, layer.linear.weight))

    def test_nonfinite_mask_verification(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                layer = MaskedLinear(2, 2)
                model = VAE(encoder=torch.nn.Sequential(layer))
                layer.mask[0, 0] = value
                before = layer.linear.weight.detach().clone()
                report = model.verify_integrity()
                self.assertFalse(report["healthy"])
                self.assertTrue(any("non-finite mask" in issue.lower() for issue in report["issues"]))
                self.assertNotIn("sparsity_audit", report)
                self.assertTrue(torch.equal(before, layer.linear.weight))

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
