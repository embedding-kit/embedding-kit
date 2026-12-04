"""
Pairwise co-occurrence datasets.

Builds a probabilistic, lazy dataset over a *population* of source datasets
(each of which is an indexable sequence of rows). Two rows are considered
**co-occurring** when both are members of the same source dataset. The
:class:`PairwiseDataset` exposes a fixed-size sample of such pairs, with the
co-occurrence value computed lazily on first access and cached.

Membership is whatever the *source* dataset says it is: ``PairwiseDataset``
builds no indexes of its own and simply uses ``row in source``. Sources are
normally :class:`~embkit.datasets.bloom.DatasetKeyBloom` instances, which
answer membership from a Bloom filter over row keys and so make the test O(1)
with no I/O. Any source exposing ``__contains__`` works; a source that only
implements the legacy sequence protocol falls back to a linear scan.

Public classes:
- :class:`PairwiseDataset` — PyTorch ``Dataset`` of (row_a, row_b, value) samples.
"""

from typing import Any, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .bloom import DatasetKeyBloom

__all__ = ["PairwiseDataset"]


class PairwiseDataset(Dataset):
    """
    A PyTorch ``Dataset`` that yields (row_a, row_b, value) samples, where
    ``value`` quantifies how often ``row_a`` and ``row_b`` co-occur across a
    population of source datasets — a rate (``denominator`` ``"any"`` or
    ``"total"``) or a raw count (``"count"``).

    The dataset is built from:
      * a list of source datasets (each an indexable sequence of rows, e.g. a
        ``LargeCsvReader`` wrapped in a
        :class:`~embkit.datasets.bloom.DatasetKeyBloom`);
      * a requested number of pair slots ``n_pairs``.

    Construction is O(1): nothing is pre-indexed here, so the cost of building
    membership filters belongs to the sources you pass in. Frequency
    computation is lazy: ``__getitem__(i)`` computes the value on first access
    and caches it.

    Row convention: rows are passed through untouched. ``__getitem__`` returns
    the rows drawn from the source, and membership is tested with those same
    rows, so whatever a source's ``__contains__`` expects is exactly what you
    get back. With :class:`~embkit.datasets.bloom.DatasetKeyBloom` that means
    the source reduces a row to its key internally, and the returned rows are
    the source's own rows.

    Args:
        datasets: A non-empty list of source datasets. Each must support
            ``len()`` and ``__getitem__``. A source that implements
            ``__contains__`` (e.g. :class:`DatasetKeyBloom`) is queried
            directly; any other source is scanned via the sequence protocol.
        n_pairs: Number of pair slots to expose (this is ``len(self)``).
        seed: Base RNG seed for the pair plan. Defaults to 0.
        denominator: ``"any"`` (default), ``"total"``, or ``"count"``.
            * ``"any"``: value = D_both / D_either (co-occurrence
              conditional on at least one row being present).
            * ``"total"``: value = D_both / N (raw corpus frequency).
            * ``"count"``: value = D_both (the number of source datasets
              containing both rows).

    Note:
        Bloom-backed sources are sized by their caller, so pass a
        ``bloom_capacity`` large enough for the distinct keys in each source;
        an undersized Bloom inflates every value.
    """
    def __init__(self, datasets: List[DatasetKeyBloom], n_pairs: int,
                 seed: int = 0,
                 denominator: str = "any"):
        # 1. Validate inputs.
        if not isinstance(datasets, (list, tuple)) or len(datasets) == 0:
            raise ValueError(
                "PairwiseDataset requires a non-empty list of source datasets."
            )
        if not isinstance(n_pairs, int) or n_pairs <= 0:
            raise ValueError(
                "PairwiseDataset requires a positive integer n_pairs."
            )
        if denominator not in ("any", "total", "count"):
            raise ValueError(
                "denominator must be 'any', 'total', or 'count', got %r." % (denominator,)
            )
        for d in datasets:
            try:
                len(d)
            except TypeError:
                raise ValueError(
                    "Every source dataset must support len() and __getitem__."
                )
        self.datasets = list(datasets)
        self.n_pairs = n_pairs
        self.seed = seed
        self.denominator = denominator

        # 2. Deterministic pair plan.
        self._pair_plan = self._build_pair_plan()
        self._pair_cache = {}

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

    def _co_occurrence_value(self, data_a: Any, data_b: Any) -> float:
        """Compute the co-occurrence value for (data_a, data_b).

        denominator == "any":
            value = D_both / D_either   (0.0 if D_either == 0)
        denominator == "total":
            value = D_both / N
        denominator == "count":
            value = D_both
        """
        D_both = 0
        D_either = 0
        for d in self.datasets:
            a = data_a in d
            b = data_b in d
            if a and b:
                D_both += 1
            if a or b:
                D_either += 1
        N = len(self.datasets)
        if self.denominator == "total":
            return D_both / N if N > 0 else 0.0
        if self.denominator == "count":
            return float(D_both)
        return D_both / D_either if D_either > 0 else 0.0

    def __len__(self) -> int:
        return self.n_pairs

    def __getitem__(self, idx: int):
        """Return (row_a, row_b, value) for the idx-th pair slot."""
        if idx < 0:
            idx += self.n_pairs
        if idx < 0 or idx >= self.n_pairs:
            raise IndexError(f"PairwiseDataset index {idx} out of range")
        if idx in self._pair_cache:
            return self._pair_cache[idx]
        ds_idx, row_a, row_b = self._pair_plan[idx]
        ds = self.datasets[ds_idx]
        data_a = ds[row_a]
        data_b = ds[row_b]
        result = (data_a, data_b, self._co_occurrence_value(data_a, data_b))
        self._pair_cache[idx] = result
        return result
