"""
Pairwise co-occurrence datasets.

Builds a probabilistic, lazy dataset over a *population* of source datasets
(each of which is an indexable sequence of rows). Two "items" (identified by a
user-supplied ``hash_item`` callable) are considered **co-occurring** when
both items' keys are present in the same source dataset. The
:class:`PairwiseDataset` exposes a fixed-size sample of such pairs, with the
co-occurrence percentage computed lazily on first access and cached.

Membership is tested with a per-dataset Bloom filter over row *keys*
(:class:`~embkit.datasets.bloom.DatasetKeyBloom`). This replaces the earlier
design that materialised a Bloom filter over *every unordered pair of rows*,
whose O(L^2) build time made construction unusable for large sources.

Public classes:
- :class:`PairwiseDataset` — PyTorch ``Dataset`` of (key_a, key_b, pct) samples.
"""

import os
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .bloom import DatasetKeyBloom

__all__ = ["PairwiseDataset"]


class PairwiseDataset(Dataset):
    """
    A PyTorch ``Dataset`` that yields (key_a, key_b, percentage) samples,
    where ``percentage`` is the co-occurrence rate of ``key_a`` and ``key_b``
    across a population of source datasets.

    The dataset is built from:
      * a list of source datasets (each an indexable sequence of rows, e.g. a
        ``LargeCsvReader``);
      * a user-supplied ``hash_item`` callable that maps a row to its key
        (e.g. ``lambda row: row['id']``);
      * a requested number of pair slots ``n_pairs``.

    Construction is O(sum(len(d) for d in datasets)) for the per-dataset key
    Bloom pre-indexing, plus O(n_pairs) for the pair plan. Frequency
    computation is lazy: ``__getitem__(i)`` computes the percentage on first
    access and caches it.

    Hashing convention: ``hash_item`` is a **key extractor** ``(row) -> key``.
    Slots are drawn as rows, but ``__getitem__`` returns the extracted *keys*,
    so downstream consumers always see keys rather than raw rows.

    Args:
        datasets: A non-empty list of source datasets. Each must support
            ``len()`` and ``__getitem__``. A source that already exposes a
            ``has(key)`` method is reused as its own membership filter.
        n_pairs: Number of pair slots to expose (this is ``len(self)``).
        hash_item: A callable ``(row) -> key`` mapping a row to the key
            used for pairing. Defaults to the identity (rows treated as
            their own keys).
        seed: Base RNG seed for the pair plan. Defaults to 0.
        denominator: ``"any"`` (default) or ``"total"``.
            * ``"any"``: percentage = D_both / D_either (co-occurrence
              conditional on at least one key being present).
            * ``"total"``: percentage = D_both / N (raw corpus frequency).
        bloom_error_rate: Target false-positive rate for the per-dataset key
            Bloom filters (default 0.01). Bloom false positives inflate the
            co-occurrence counts, so lower it for large populations.
        bloom_files: Optional list of Bloom file paths, one per source
            dataset (``None`` entries are allowed). A path that exists on
            disk is loaded instead of re-iterating the source; a path that
            does not exist yet is written after the filter is built, so the
            expensive first pass over the source happens only once. Must be
            used with the same ``hash_item`` on every run.

    Note:
        Bloom filters are sized from ``len(dataset)``. Sources whose
        ``__len__`` overstates the number of distinct keys (many duplicates)
        get a larger filter than needed but stay accurate.
    """
    def __init__(self, datasets, n_pairs: int,
                 hash_item: Optional[Callable[[Any], Any]] = None,
                 seed: int = 0,
                 denominator: str = "any",
                 bloom_error_rate: float = 0.01,
                 bloom_files: Optional[Sequence[Optional[str]]] = None):
        # 1. Validate inputs.
        if not isinstance(datasets, (list, tuple)) or len(datasets) == 0:
            raise ValueError(
                "PairwiseDataset requires a non-empty list of source datasets."
            )
        if not isinstance(n_pairs, int) or n_pairs <= 0:
            raise ValueError(
                "PairwiseDataset requires a positive integer n_pairs."
            )
        if denominator not in ("any", "total"):
            raise ValueError(
                "denominator must be 'any' or 'total', got %r." % (denominator,)
            )
        for d in datasets:
            try:
                len(d)
            except TypeError:
                raise ValueError(
                    "Every source dataset must support len() and __getitem__."
                )
        if bloom_files is not None and len(bloom_files) != len(datasets):
            raise ValueError(
                f"bloom_files has {len(bloom_files)} entries but there are "
                f"{len(datasets)} source datasets; pass one path per dataset "
                "(use None for datasets that should not be cached)."
            )

        self.datasets = list(datasets)
        self.n_pairs = n_pairs
        self._hash_item = hash_item if hash_item is not None else (lambda x: x)
        self.seed = seed
        self.denominator = denominator
        self._bloom_error_rate = bloom_error_rate

        # 2. Per-dataset key pre-indexing (Bloom over row keys). Datasets
        #    that already expose .has() are reused as their own filter.
        #    Capacity comes from len(dataset) so the configured false-positive
        #    rate actually holds; an undersized Bloom inflates every pct.
        key_blooms = []
        for i, d in enumerate(self.datasets):
            path = bloom_files[i] if bloom_files is not None else None
            if callable(getattr(d, "has", None)):
                # Caller supplies its own membership test; nothing to build.
                if path is not None:
                    raise ValueError(
                        "bloom_files entry %d is ignored because dataset %d "
                        "already provides has(); remove the entry." % (i, i)
                    )
                key_blooms.append(d)
            else:
                key_blooms.append(self._build_key_bloom(d, path))
        self._key_blooms = key_blooms

        # 3. Deterministic pair plan.
        self._pair_plan = self._build_pair_plan()
        self._pair_cache = {}

    def _build_key_bloom(self, dataset, bloom_file: Optional[str]) -> DatasetKeyBloom:
        """Build (or load) the key Bloom for one source dataset.

        When ``bloom_file`` names an existing file it is loaded, skipping the
        full pass over ``dataset``. Otherwise the filter is built and, if a
        path was given, persisted so later runs are cheap.
        """
        if bloom_file is not None and os.path.exists(bloom_file):
            return DatasetKeyBloom(
                dataset,
                hash_item=self._hash_item,
                bloom_error_rate=self._bloom_error_rate,
                bloom_file=bloom_file,
            )
        bloom = DatasetKeyBloom(
            dataset,
            hash_item=self._hash_item,
            bloom_capacity=max(1, len(dataset)),
            bloom_error_rate=self._bloom_error_rate,
        )
        if bloom_file is not None:
            bloom.save(bloom_file)
        return bloom

    def _build_pair_plan(self) -> List[Tuple[int, int, int]]:
        """Build a deterministic, seeded list of (ds_idx, row_a, row_b) slots.

        Each slot picks a source dataset weighted by its length, then two
        distinct random row indices from that dataset. The resulting plan is
        reproducible from (seed, dataset lengths) alone.
        """
        lengths = [len(d) for d in self.datasets]
        if any(l < 2 for l in lengths):
            # Need at least 2 rows per dataset to form a pair.
            # Filter to datasets with >= 2 rows for sampling; if none, raise.
            usable = [(i, l) for i, l in enumerate(lengths) if l >= 2]
            if not usable:
                raise ValueError(
                    "PairwiseDataset requires at least one source dataset with "
                    ">= 2 rows to form pairs."
                )
        else:
            usable = list(enumerate(lengths))

        ds_indices = [i for i, _ in usable]
        ds_lengths = [l for _, l in usable]
        total = sum(ds_lengths)
        # Probability of picking dataset i is proportional to its length.
        probs = np.array(ds_lengths, dtype=np.float64) / total

        wi = torch.utils.data.get_worker_info()
        # main process: wid=0; DataLoader worker i: wid=i+1 — all distinct.
        wid = (wi.id + 1) if wi is not None else 0
        rng = np.random.default_rng(self.seed * 10_001 + wid)

        plan = []
        for _ in range(self.n_pairs):
            ds_local = int(rng.choice(len(ds_indices), p=probs))
            ds_idx = ds_indices[ds_local]
            ds_len = ds_lengths[ds_local]
            # Two distinct rows from this dataset.
            row_a = int(rng.integers(0, ds_len))
            row_b = int(rng.integers(0, ds_len))
            while row_b == row_a and ds_len > 1:
                row_b = int(rng.integers(0, ds_len))
            plan.append((ds_idx, row_a, row_b))
        return plan

    def _co_occurrence_pct(self, key_a: Any, key_b: Any) -> float:
        """Compute the co-occurrence percentage for (key_a, key_b).

        denominator == "any":
            pct = D_both / D_either   (0.0 if D_either == 0)
        denominator == "total":
            pct = D_both / N
        """
        D_both = 0
        D_either = 0
        for bloom in self._key_blooms:
            a = bloom.has(key_a)
            b = bloom.has(key_b)
            if a and b:
                D_both += 1
            if a or b:
                D_either += 1
        N = len(self._key_blooms)
        if self.denominator == "total":
            return D_both / N if N > 0 else 0.0
        return D_both / D_either if D_either > 0 else 0.0

    def __len__(self) -> int:
        return self.n_pairs

    def __getitem__(self, idx: int):
        """Return (key_a, key_b, percentage) for the idx-th pair slot."""
        if idx < 0:
            idx += self.n_pairs
        if idx < 0 or idx >= self.n_pairs:
            raise IndexError(f"PairwiseDataset index {idx} out of range")
        if idx in self._pair_cache:
            return self._pair_cache[idx]
        ds_idx, row_a, row_b = self._pair_plan[idx]
        ds = self.datasets[ds_idx]
        key_a = self._hash_item(ds[row_a])
        key_b = self._hash_item(ds[row_b])
        result = (key_a, key_b, self._co_occurrence_pct(key_a, key_b))
        self._pair_cache[idx] = result
        return result
