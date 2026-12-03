"""Smoke tests for the bundled example scripts.

The examples are plain scripts rather than an installed package, so they are loaded
by path. Only the pure helpers are exercised here; the plotting entry points need a
display and are left to manual runs.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_example(name: str):
    path = _REPO_ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"example_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAnalyzeEmbeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_example("analyze_embeddings")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.labels = pd.Series(["a", "a", "b", "b"], index=["s1", "s2", "s3", "s4"], name="label")
        self.labels.to_csv(os.path.join(self.dir, "labels.tsv"), sep="\t")

    def tearDown(self):
        self._tmp.cleanup()

    def _load(self, text: str):
        path = os.path.join(self.dir, "emb.tsv")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return self.mod.load_pair(path, os.path.join(self.dir, "labels.tsv"))

    def test_no_header(self):
        emb, labels = self._load("s1\t1\t2\ns2\t3\t4\ns3\t5\t6\ns4\t7\t8\n")
        self.assertEqual(list(emb.columns), ["dim_0", "dim_1"])
        self.assertEqual(list(emb.index), ["s1", "s2", "s3", "s4"])
        self.assertTrue((emb["dim_0"].to_numpy() == [1, 3, 5, 7]).all())
        self.assertEqual(list(labels), ["a", "a", "b", "b"])

    def test_named_header(self):
        emb, _ = self._load("sample\tmu_0\tmu_1\ns1\t1\t2\ns2\t3\t4\ns3\t5\t6\ns4\t7\t8\n")
        self.assertEqual(list(emb.columns), ["dim_0", "dim_1"])
        self.assertEqual(len(emb), 4)

    def test_unnamed_header(self):
        # ``train-vae --save-latent`` writes a header whose first cell is empty
        emb, _ = self._load("\tmu_0\tmu_1\ns1\t1\t2\ns2\t3\t4\ns3\t5\t6\ns4\t7\t8\n")
        self.assertEqual(list(emb.columns), ["dim_0", "dim_1"])
        self.assertEqual(list(emb.index), ["s1", "s2", "s3", "s4"])

    def test_no_shared_samples_raises(self):
        with self.assertRaises(ValueError):
            self._load("x1\t1\t2\nx2\t3\t4\n")


if __name__ == "__main__":
    unittest.main()
