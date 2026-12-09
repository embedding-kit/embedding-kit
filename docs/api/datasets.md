# Datasets API

Adapters that turn large, sparse collections into `torch.utils.data.Dataset`s.

`DatasetKeyBloom` wraps a source dataset and builds (or loads) a Bloom filter over
the *keys* of its rows, giving fast approximate membership tests (`row in dataset`)
for datasets too large to hold in memory. The filter is backed by `rbloom`, which
supports saving and reloading it to disk.

`PairwiseDataset` samples pairs of rows from a population of such sources and
reports how often the two rows co-occur, which is how co-occurrence-style training
sets (e.g. "genes appearing in the same pathway") are built without materialising
every pair. Only the scalar co-occurrence value is memoised, in a bounded LRU cache
(`cache_size`); the rows themselves are re-read from the source on every access, so
memory does not grow with `n_pairs` or with row width.

## DatasetKeyBloom

::: embkit.datasets.bloom.DatasetKeyBloom
    options:
      show_source: false
      members:
        - __init__
        - has
        - save
        - size_in_bits
      merge_init_into_class: true

## PairwiseDataset

::: embkit.datasets.pair.PairwiseDataset
    options:
      show_source: false
      members:
        - __init__
        - __len__
        - __getitem__
      merge_init_into_class: true

## hash_sha256

::: embkit.datasets.bloom.hash_sha256
    options:
      show_source: false
