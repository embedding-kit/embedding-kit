import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from embkit.optimize import fit


class TupleInputDataset(Dataset):
    def __init__(self, x_left: torch.Tensor, x_right: torch.Tensor):
        self.x_left = x_left
        self.x_right = x_right
        self.y = x_left + x_right

    def __len__(self) -> int:
        return self.x_left.shape[0]

    def __getitem__(self, idx: int):
        inputs = (self.x_left[idx], self.x_right[idx])
        target = self.y[idx]
        return inputs, target


class TupleInputModel(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, inputs):
        left, right = inputs
        return (left + right) * self.scale


class TestFitTupleInputs(unittest.TestCase):
    def test_fit_handles_tuple_inputs(self):
        torch.manual_seed(7)
        x_left = torch.randn(12, 4)
        x_right = torch.randn(12, 4)
        dataset = TupleInputDataset(x_left, x_right)
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        model = TupleInputModel(width=4)

        final_loss = fit(model=model, X=loader, epochs=2, progress=False)

        self.assertIsInstance(final_loss, float)
        self.assertIn("loss", model.history)
        self.assertEqual(len(model.history["loss"]), 2)


class FeaturesOnlyDataset(Dataset):
    """Dataset that yields only features (no targets) — invalid for fit."""
    def __init__(self, x: torch.Tensor):
        self.x = x

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx]


class TestFitDatasetInputs(unittest.TestCase):
    def test_fit_rejects_dataset_without_targets(self):
        dataset = FeaturesOnlyDataset(torch.randn(8, 4))
        model = nn.Linear(4, 2)
        with self.assertRaises(ValueError):
            fit(model=model, X=dataset, epochs=1, progress=False)

    def test_fit_accepts_dataset_with_tuple_inputs(self):
        torch.manual_seed(7)
        x_left = torch.randn(12, 4)
        x_right = torch.randn(12, 4)
        dataset = TupleInputDataset(x_left, x_right)
        model = TupleInputModel(width=4)

        final_loss = fit(model=model, X=dataset, epochs=2, progress=False)

        self.assertIsInstance(final_loss, float)
        self.assertEqual(len(model.history["loss"]), 2)


class TestFitDataFrameInputs(unittest.TestCase):
    def test_fit_dataframe_requires_y(self):
        df = pd.DataFrame(np.random.randn(8, 4))
        model = nn.Linear(4, 2)
        with self.assertRaises(ValueError):
            fit(model=model, X=df, epochs=1, progress=False)

    def test_fit_dataframe_pairs_x_with_y(self):
        torch.manual_seed(3)
        x = torch.randn(8, 4)
        y = x.mean(dim=1, keepdim=True)
        df = pd.DataFrame(x.numpy())
        model = nn.Linear(4, 1)

        final_loss = fit(model=model, X=df, y=y, epochs=1, batch_size=4,
                         progress=False, device=torch.device("cpu"))

        self.assertIsInstance(final_loss, float)
        self.assertEqual(len(model.history["loss"]), 1)


if __name__ == "__main__":
    unittest.main()
