"""Unit tests for the Bloom-backed datasets (``embkit.datasets.bloom`` and
``embkit.datasets.pair``)."""
import os
import tempfile
import unittest
from unittest import mock

from torch.utils.data import Dataset

from embkit.datasets.bloom import DatasetKeyBloom, hash_sha256
from embkit.datasets.pair import PairwiseDataset


class _ListDataset(Dataset):
    """Minimal in-memory dataset fixture."""
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class TestHashSha256(unittest.TestCase):
    def test_stable_and_int(self):
        self.assertEqual(hash_sha256("abc"), hash_sha256("abc"))
        self.assertIsInstance(hash_sha256("abc"), int)

    def test_distinct_for_distinct_keys(self):
        self.assertNotEqual(hash_sha256("a"), hash_sha256("b"))


class TestDatasetKeyBloom(unittest.TestCase):
    def test_membership_with_identity_keys(self):
        b = DatasetKeyBloom(["k1", "k2", "k3"], hash_item=lambda r: r, bloom_capacity=100)
        for k in ("k1", "k2", "k3"):
            self.assertIn(k, b)
        self.assertNotIn("not-in-filter", b)

    def test_membership_with_key_extractor(self):
        rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        b = DatasetKeyBloom(rows, hash_item=lambda r: r["id"], bloom_capacity=100)
        self.assertTrue(b.has("a"))
        self.assertFalse(b.has("zzz"))

    def test_save_load_roundtrip(self):
        b = DatasetKeyBloom(["a", "b", "c"], hash_item=lambda r: r, bloom_capacity=100)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "bloom.bin")
            b.save(p)
            b2 = DatasetKeyBloom([], hash_item=lambda r: r, bloom_file=p)
            for k in ("a", "b", "c"):
                self.assertIn(k, b2)
            self.assertNotIn("zzz", b2)


class TestPairwiseDataset(unittest.TestCase):
    def setUp(self):
        # 3 source datasets of 4 rows each:
        #   d0: a b c d
        #   d1: a b e f
        #   d2: a c g h
        # Known facts for denominator math (N=3):
        #   (a,c): D_both=2 (d0,d2), D_either=3 (d0,d1,d2) -> any=2/3, total=2/3
        #   (e,f): D_both=1 (d1),     D_either=1           -> any=1,   total=1/3
        #   (a,d): D_both=1 (d0),     D_either=3           -> any=1/3, total=1/3
        #   (zzz,qqq): D_both=0, D_either=0 -> 0.0 in both modes
        self.d0 = _ListDataset(["a", "b", "c", "d"])
        self.d1 = _ListDataset(["a", "b", "e", "f"])
        self.d2 = _ListDataset(["a", "c", "g", "h"])
        self.datasets = [self.d0, self.d1, self.d2]

    def _make(self, **kw):
        kw.setdefault("hash_item", lambda r: r)
        return PairwiseDataset(self.datasets, **kw)

    def test_len_matches_n_pairs(self):
        self.assertEqual(len(self._make(n_pairs=37)), 37)

    def test_getitem_returns_3tuple(self):
        ds = self._make(n_pairs=10, seed=42)
        key_a, key_b, pct = ds[0]
        self.assertIsInstance(key_a, str)
        self.assertIsInstance(key_b, str)
        self.assertIsInstance(pct, float)
        self.assertGreaterEqual(pct, 0.0)
        self.assertLessEqual(pct, 1.0)

    def test_getitem_returns_keys_not_rows(self):
        # hash_item maps a row to its key; __getitem__ must yield the key.
        rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
        ds = PairwiseDataset([_ListDataset(rows)], n_pairs=10, seed=0,
                             hash_item=lambda r: r["id"])
        for i in range(10):
            key_a, key_b, pct = ds[i]
            self.assertIsInstance(key_a, str)
            self.assertIsInstance(key_b, str)
            self.assertIn(key_a, {"a", "b", "c", "d"})

    def test_negative_index_and_out_of_range(self):
        ds = self._make(n_pairs=5, seed=1)
        self.assertEqual(ds[-1], ds[4])
        with self.assertRaises(IndexError):
            ds[5]
        with self.assertRaises(IndexError):
            ds[-6]

    def test_deterministic_same_seed(self):
        d1 = self._make(n_pairs=50, seed=7)
        d2 = self._make(n_pairs=50, seed=7)
        for i in range(50):
            self.assertEqual(d1[i], d2[i])

    def test_different_seeds_differ(self):
        d1 = self._make(n_pairs=100, seed=1)
        d2 = self._make(n_pairs=100, seed=2)
        diffs = sum(1 for i in range(100) if d1[i] != d2[i])
        self.assertGreater(diffs, 0)

    def test_denominator_any_vs_total(self):
        ds_any = self._make(n_pairs=5, seed=0, denominator="any")
        ds_tot = self._make(n_pairs=5, seed=0, denominator="total")
        self.assertAlmostEqual(ds_any._co_occurrence_pct("a", "c"), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_pct("a", "c"), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_any._co_occurrence_pct("e", "f"), 1.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_pct("e", "f"), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_any._co_occurrence_pct("a", "d"), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_pct("a", "d"), 1.0 / 3.0, places=6)

    def test_neither_present_pct_zero(self):
        ds = self._make(n_pairs=5, seed=0)
        self.assertEqual(ds._co_occurrence_pct("zzz", "qqq"), 0.0)

    def test_bloom_files_roundtrip(self):
        # First construction builds and persists the key blooms; the second
        # loads them from disk and must produce identical samples.
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, f"b{i}.bin") for i in range(3)]
            ds1 = self._make(n_pairs=20, seed=3, bloom_files=paths)
            for p in paths:
                self.assertTrue(os.path.exists(p))
            ds2 = self._make(n_pairs=20, seed=3, bloom_files=paths)
            for i in range(20):
                self.assertEqual(ds1[i], ds2[i])

    def test_bloom_files_partial_none_entries(self):
        # None entries are allowed: only some datasets are cached.
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, "b0.bin"), None, None]
            ds1 = self._make(n_pairs=10, seed=4, bloom_files=paths)
            self.assertTrue(os.path.exists(paths[0]))
            ds2 = self._make(n_pairs=10, seed=4, bloom_files=paths)
            for i in range(10):
                self.assertEqual(ds1[i], ds2[i])

    def test_bloom_files_length_mismatch(self):
        with self.assertRaises(ValueError):
            self._make(n_pairs=5, bloom_files=["a.bin"])

    def test_bloom_files_rejected_for_has_capable_dataset(self):
        b = DatasetKeyBloom(["a", "b"], hash_item=lambda r: r, bloom_capacity=50)
        with self.assertRaises(ValueError):
            PairwiseDataset([b], n_pairs=4, hash_item=lambda r: r,
                            bloom_files=["ignored.bin"])

    def test_worker_determinism(self):
        class _FakeWI:
            def __init__(self, id):
                self.id = id

        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0 = list(PairwiseDataset(self.datasets, n_pairs=50,
                                           hash_item=lambda r: r, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(1)):
            plan_w1 = list(PairwiseDataset(self.datasets, n_pairs=50,
                                           hash_item=lambda r: r, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0_again = list(PairwiseDataset(self.datasets, n_pairs=50,
                                                 hash_item=lambda r: r, seed=11)._pair_plan)
        self.assertNotEqual(plan_w0, plan_w1)
        self.assertEqual(plan_w0, plan_w0_again)

    def test_worker_seeds_are_distinct_from_main_process(self):
        class _FakeWI:
            def __init__(self, id):
                self.id = id

        with mock.patch("torch.utils.data.get_worker_info", return_value=None):
            plan_main = list(PairwiseDataset(self.datasets, n_pairs=50,
                                             hash_item=lambda r: r, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0 = list(PairwiseDataset(self.datasets, n_pairs=50,
                                           hash_item=lambda r: r, seed=11)._pair_plan)
        self.assertNotEqual(plan_main, plan_w0)

    def test_reuses_dataset_key_bloom_instance(self):
        # A dataset that already exposes .has() is used directly.
        b = DatasetKeyBloom(["a", "b"], hash_item=lambda r: r, bloom_capacity=50)
        d = _ListDataset(["a", "b"])
        ds = PairwiseDataset([d], n_pairs=4, hash_item=lambda r: r, seed=0)
        self.assertIsNot(ds._key_blooms[0], b)  # plain dataset gets a new bloom
        # But if the dataset itself IS a DatasetKeyBloom, it is reused.
        ds2 = PairwiseDataset([b], n_pairs=4, hash_item=lambda r: r, seed=0)
        self.assertIs(ds2._key_blooms[0], b)

    def test_error_on_empty_datasets(self):
        with self.assertRaises(ValueError):
            PairwiseDataset([], n_pairs=10)

    def test_error_on_invalid_denominator(self):
        with self.assertRaises(ValueError):
            self._make(n_pairs=10, denominator="bogus")

    def test_error_on_invalid_n_pairs(self):
        with self.assertRaises(ValueError):
            PairwiseDataset(self.datasets, n_pairs=0)

    def test_error_on_dataset_without_len(self):
        class NoLen:
            def __getitem__(self, idx):
                return "a"

        with self.assertRaises(ValueError):
            PairwiseDataset([NoLen()], n_pairs=10)

    def test_error_on_too_few_rows(self):
        with self.assertRaises(ValueError):
            PairwiseDataset([_ListDataset(["solo"])], n_pairs=10)

    def test_works_with_mixed_sized_datasets(self):
        big = _ListDataset([f"k{i}" for i in range(20)])
        small = _ListDataset(["x", "y"])
        ds = PairwiseDataset([big, small], n_pairs=50, hash_item=lambda r: r, seed=0)
        for i in range(50):
            a, b, pct = ds[i]
            self.assertIsInstance(a, str)
            self.assertIsInstance(pct, float)
            self.assertGreaterEqual(pct, 0.0)
            self.assertLessEqual(pct, 1.0)


if __name__ == "__main__":
    unittest.main()
