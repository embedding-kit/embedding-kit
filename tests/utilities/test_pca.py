"""Unit tests for ``embkit.utilities.pca.run_pca``."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from embkit.utilities.pca import run_pca


class TestRunPCA(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.raw = rng.normal(size=(40, 6)).astype(np.float32)
        self.df = pd.DataFrame(self.raw, index=[f"s{i}" for i in range(40)],
                               columns=[f"G{i}" for i in range(6)])
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "toy.tsv")
        # pandas writes a leading empty cell on the header line, the layout that used
        # to make run_pca silently drop a data column
        self.df.to_csv(self.path, sep="\t")

    def tearDown(self):
        self._tmp.cleanup()

    def test_matches_sklearn(self):
        from sklearn.decomposition import PCA
        out = run_pca(self.path, 3)
        self.assertEqual(out.shape, (40, 3))
        self.assertEqual(list(out.index), list(self.df.index))
        ref = PCA(n_components=3).fit_transform(self.raw.astype(np.float64))
        # components are unique only up to sign
        self.assertTrue(np.allclose(np.abs(out.to_numpy()), np.abs(ref), atol=1e-4))

    def test_chunking_does_not_change_result(self):
        full = run_pca(self.path, 3, chunk_size=10_000)
        for chunk in (1, 7, 39):
            out = run_pca(self.path, 3, chunk_size=chunk)
            self.assertTrue(np.allclose(out.to_numpy(), full.to_numpy(), atol=1e-5),
                            msg=f"chunk_size={chunk} changed the result")

    def test_train_rows_does_not_change_result(self):
        full = run_pca(self.path, 3, train_rows=10_000)
        out = run_pca(self.path, 3, train_rows=40)
        self.assertTrue(np.allclose(out.to_numpy(), full.to_numpy(), atol=1e-5))

    def test_uses_every_data_column(self):
        out = run_pca(self.path, 6)
        self.assertEqual(out.shape, (40, 6))
        self.assertTrue(np.isfinite(out.to_numpy()).all())

    def test_output_file_written(self):
        out_path = os.path.join(self._tmp.name, "toy.pca.tsv")
        out = run_pca(self.path, 2, output_file=out_path)
        on_disk = pd.read_csv(out_path, sep="\t", index_col=0)
        self.assertTrue(np.allclose(on_disk.to_numpy(), out.to_numpy()))

    def test_argument_validation(self):
        with self.assertRaises(ValueError):
            run_pca(self.path, 2, chunk_size=0)
        with self.assertRaises(ValueError):
            run_pca(self.path, 2, train_rows=0)
        with self.assertRaises(ValueError):
            run_pca(self.path, 7)


if __name__ == "__main__":
    unittest.main()
