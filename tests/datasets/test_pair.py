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
    """Minimal in-memory dataset fixture with no membership index of its own."""
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        if idx >= len(self.rows):
            raise IndexError(idx)
        return self.rows[idx]


class TestHashSha256(unittest.TestCase):
    def test_stable_and_int(self):
        self.assertEqual(hash_sha256("abc"), hash_sha256("abc"))
        self.assertIsInstance(hash_sha256("abc"), int)

    def test_distinct_for_distinct_keys(self):
        self.assertNotEqual(hash_sha256("a"), hash_sha256("b"))


class TestDatasetKeyBloom(unittest.TestCase):
    def test_membership_with_identity_keys(self):
        b = DatasetKeyBloom(["k1", "k2", "k3"], key=lambda r: r, bloom_capacity=100)
        for k in ("k1", "k2", "k3"):
            self.assertIn(k, b)
        self.assertNotIn("not-in-filter", b)

    def test_membership_with_key_extractor(self):
        rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        b = DatasetKeyBloom(rows, key=lambda r: r["id"], bloom_capacity=100)
        # has() applies the extractor, so it accepts a row...
        self.assertTrue(b.has({"id": "a"}))
        self.assertFalse(b.has({"id": "zzz"}))
        # ...and so does the `in` operator.
        self.assertIn({"id": "b"}, b)
        self.assertNotIn({"id": "zzz"}, b)

    def test_identity_key_makes_rows_and_keys_interchangeable(self):
        # With the default identity extractor no `key` needs to be passed and a
        # bare key is its own row.
        b = DatasetKeyBloom(["a", "b", "c"], bloom_capacity=100)
        self.assertTrue(b.has("a"))
        self.assertFalse(b.has("zzz"))

    def test_save_load_roundtrip(self):
        b = DatasetKeyBloom(["a", "b", "c"], key=lambda r: r, bloom_capacity=100)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "bloom.bin")
            b.save(p)
            b2 = DatasetKeyBloom([], key=lambda r: r, bloom_file=p)
            for k in ("a", "b", "c"):
                self.assertIn(k, b2)
            self.assertNotIn("zzz", b2)

    def test_len_is_source_row_count(self):
        b = DatasetKeyBloom(["a", "b", "c"], bloom_capacity=1000)
        self.assertEqual(len(b), 3)
        # size_in_bits() is the Bloom width, which is much larger than the row count.
        self.assertGreater(b.size_in_bits(), len(b))

    def test_getitem_delegates_to_source(self):
        b = DatasetKeyBloom(["a", "b", "c"], bloom_capacity=100)
        self.assertEqual(b[0], "a")
        self.assertEqual(b[2], "c")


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
        self.d0 = self._bloom(["a", "b", "c", "d"])
        self.d1 = self._bloom(["a", "b", "e", "f"])
        self.d2 = self._bloom(["a", "c", "g", "h"])
        self.datasets = [self.d0, self.d1, self.d2]

    @staticmethod
    def _bloom(rows):
        """Wrap rows in a DatasetKeyBloom (identity key: a row is its own key)."""
        return DatasetKeyBloom(rows, bloom_capacity=max(2, len(rows)))

    def _make(self, **kw):
        return PairwiseDataset(self.datasets, **kw)

    def test_len_matches_n_pairs(self):
        self.assertEqual(len(self._make(n_pairs=37)), 37)

    def test_getitem_returns_3tuple(self):
        ds = self._make(n_pairs=10, seed=42)
        row_a, row_b, value = ds[0]
        self.assertIsInstance(row_a, str)
        self.assertIsInstance(row_b, str)
        self.assertIsInstance(value, float)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)

    def test_getitem_returns_source_rows(self):
        # Rows are passed through untouched: a DatasetKeyBloom reduces a row to
        # its key for membership but still yields the source's own rows.
        rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
        ds = PairwiseDataset([DatasetKeyBloom(rows, key=lambda r: r["id"],
                                              bloom_capacity=10)],
                             n_pairs=10, seed=0)
        for i in range(10):
            row_a, row_b, value = ds[i]
            self.assertIsInstance(row_a, dict)
            self.assertIsInstance(row_b, dict)
            self.assertIn(row_a["id"], {"a", "b", "c", "d"})
            self.assertIn(row_b["id"], {"a", "b", "c", "d"})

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
        self.assertAlmostEqual(ds_any._co_occurrence_value("a", "c"), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_value("a", "c"), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_any._co_occurrence_value("e", "f"), 1.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_value("e", "f"), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_any._co_occurrence_value("a", "d"), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(ds_tot._co_occurrence_value("a", "d"), 1.0 / 3.0, places=6)

    def test_denominator_count(self):
        ds = self._make(n_pairs=5, seed=0, denominator="count")
        self.assertEqual(ds._co_occurrence_value("a", "c"), 2.0)
        self.assertEqual(ds._co_occurrence_value("e", "f"), 1.0)
        self.assertEqual(ds._co_occurrence_value("a", "d"), 1.0)
        # Always a float, even when the count is a whole number.
        self.assertIsInstance(ds._co_occurrence_value("a", "c"), float)

    def test_neither_present_pct_zero(self):
        ds = self._make(n_pairs=5, seed=0)
        self.assertEqual(ds._co_occurrence_value("zzz", "qqq"), 0.0)

    def test_getitem_caches_result(self):
        ds = self._make(n_pairs=5, seed=0)
        first = ds[0]
        self.assertIn(0, ds._value_cache)
        # Only the scalar value is memoised; the rows are never retained.
        self.assertIsInstance(ds._value_cache[0], float)
        self.assertEqual(ds[0], first)

    def test_works_with_plain_source_datasets(self):
        # A source without __contains__ is scanned via the sequence protocol.
        plain = [_ListDataset(["a", "b", "c", "d"]), _ListDataset(["a", "b", "e", "f"])]
        ds = PairwiseDataset(plain, n_pairs=10, seed=0)
        for i in range(10):
            row_a, row_b, value = ds[i]
            self.assertIsInstance(row_a, str)
            self.assertIsInstance(value, float)
        # "a" is in both sources, "c" only in the first: D_both=1, D_either=2.
        self.assertAlmostEqual(ds._co_occurrence_value("a", "c"), 0.5, places=6)

    def test_worker_determinism(self):
        class _FakeWI:
            def __init__(self, id):
                self.id = id

        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0 = list(PairwiseDataset(self.datasets, n_pairs=50, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(1)):
            plan_w1 = list(PairwiseDataset(self.datasets, n_pairs=50, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0_again = list(PairwiseDataset(self.datasets, n_pairs=50, seed=11)._pair_plan)
        self.assertNotEqual(plan_w0, plan_w1)
        self.assertEqual(plan_w0, plan_w0_again)

    def test_worker_seeds_are_distinct_from_main_process(self):
        class _FakeWI:
            def __init__(self, id):
                self.id = id

        with mock.patch("torch.utils.data.get_worker_info", return_value=None):
            plan_main = list(PairwiseDataset(self.datasets, n_pairs=50, seed=11)._pair_plan)
        with mock.patch("torch.utils.data.get_worker_info", return_value=_FakeWI(0)):
            plan_w0 = list(PairwiseDataset(self.datasets, n_pairs=50, seed=11)._pair_plan)
        self.assertNotEqual(plan_main, plan_w0)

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
            PairwiseDataset([self._bloom(["solo"])], n_pairs=10)

    def test_works_with_mixed_sized_datasets(self):
        big = self._bloom([f"k{i}" for i in range(20)])
        small = self._bloom(["x", "y"])
        ds = PairwiseDataset([big, small], n_pairs=50, seed=0)
        for i in range(50):
            a, b, value = ds[i]
            self.assertIsInstance(a, str)
            self.assertIsInstance(value, float)
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
