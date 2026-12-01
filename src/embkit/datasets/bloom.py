"""
Bloom filter-based datasets for key based membership.


Public classes:
- :class:`DatasetKeyBloom` — per-dataset key membership (Bloom filter).
"""

from hashlib import sha256
from typing import Any, Callable, Optional
from torch.utils.data import Dataset

__all__ = ["DatasetKeyBloom", "hash_sha256"]


def hash_sha256(obj):
    """Fold any object into a stable signed 128-bit integer (the first 16
    bytes of the SHA-256 of ``str(obj)``). Used to give ``rbloom`` an integer
    hash of user keys of any hashable type."""
    h = sha256(str(obj).encode()).digest()
    return int.from_bytes(h[:16], "big", signed=True)


class DatasetKeyBloom(Dataset):
    """
    A per-dataset Bloom filter over the *keys* of rows in a source dataset.

    A row is any item in the dataset; the user-provided ``hash_item`` is
    called on each row to extract the key that is then inserted into the
    Bloom filter. This is the "pre-indexing" step: after construction,
    membership tests for a key are O(1) with no further I/O to the source
    dataset.

    Hashing convention:
      * ``hash_item`` is a **key extractor** ``(row) -> key``. It is applied
        only at add-time, when iterating the source dataset. At query time,
        the caller passes the *key* directly (i.e. the value they would get
        from ``hash_item(row)`` for some row).
      * The extracted key is folded to a stable integer via
        :func:`embkit.datasets.bloom.hash_sha256` for the underlying
        ``rbloom.Bloom``, so any hashable key type (str, int, tuple, bytes)
        works.

    Args:
        dataset: An iterable of rows (e.g. a ``LargeCsvReader``). It will be
            fully iterated exactly once at construction.
        hash_item: A callable ``(row) -> key``. Defaults to the identity
            (rows treated as their own keys).
        bloom_capacity: Expected number of distinct keys in the dataset.
            Controls the Bloom filter size.
        bloom_error_rate: Target false-positive rate (default 0.01).
        bloom_file: Optional path to load a pre-existing filter from
            (skips the iteration). Must have been built with the same
            ``hash_item``.
    """

    def __init__(self, dataset, hash_item: Optional[Callable[[Any], Any]] = None,
                 bloom_capacity: int = 1000, bloom_error_rate: float = 0.01,
                 bloom_file: Optional[str] = None):
        from rbloom import Bloom  # local import so module import stays light
        self._hash_item = hash_item if hash_item is not None else (lambda x: x)
        # rbloom requires an integer hash; fold user keys through sha256.
        # Applied to the KEY (not the row) at both add-time and query-time.
        self._rbloom_hash = hash_sha256
        if bloom_file is not None:
            self._bloom = Bloom.load(bloom_file, self._rbloom_hash)
        else:
            self._bloom = Bloom(
                expected_items=bloom_capacity,
                false_positive_rate=bloom_error_rate,
                hash_func=self._rbloom_hash,
            )
            # Iterate fully so the filter is complete; the dataset may not
            # be re-iterable, so this single pass is authoritative.
            # Extract the key from each row and add the key (rbloom hashes
            # the key via hash_sha256 internally).
            for row in dataset:
                self._bloom.add(self._hash_item(row))
        self._size = self._bloom.size_in_bits
        self._dataset = dataset

    def has(self, key: Any) -> bool:
        """True (possibly with a small false-positive rate) if the key was added."""
        return key in self._bloom

    def __contains__(self, key: Any) -> bool:
        return self.has(key)

    def save(self, bloom_file: str) -> None:
        self._bloom.save(bloom_file)

    def size_in_bits(self) -> int:
        return self._size

    def __len__(self) -> int:
        """Number of bits in the underlying Bloom filter (not items)."""
        return len(self._dataset)

    def __getitem__(self, idx: int):
        return self._dataset[idx]

