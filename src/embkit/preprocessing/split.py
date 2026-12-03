"""
Label-stratified train / validation / test splits.

A random split can leave a rare class entirely out of training or validation,
which makes the embedding look worse (or better) than it is. Splitting within
each label keeps every class represented in proportion, and capping the number
of samples per label stops a few large classes from dominating training.

- :func:`split_by_label` — deterministic, stratified index split with optional caps.

Ported from UniVII (``univii.preprocessing.split_by_label``).
"""
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def split_by_label(labels: Sequence, train_fraction: float = 0.8, val_fraction: float = 0.1,
                   train_cap: Optional[int] = None, val_cap: Optional[int] = None,
                   max_per_label: Optional[int] = None, seed: int = 0) -> Dict[str, np.ndarray]:
    """
    Stratify samples by label into train / validation / test index arrays.

    Within each label the samples are shuffled, the first ``train_fraction``
    go to training, the next ``val_fraction`` to validation and the rest to
    test. Samples left over by a cap go to the test set. The three index arrays
    never overlap and together cover every sample.

    Fractions are rounded down per label, so a label with very few samples can
    end up with no training or validation samples; check ``np.unique`` of the
    training labels if you have rare classes.

    Args:
        labels: One label per sample.
        train_fraction: Fraction of each label's (possibly capped) pool used for training.
        val_fraction: Fraction used for validation. ``train_fraction + val_fraction`` must be < 1.
        train_cap: Optional maximum number of training samples per label.
        val_cap: Optional maximum number of validation samples per label.
        max_per_label: Optional cap on each label's pool before fractions are
            applied; overflow goes to test. Mutually exclusive with
            ``train_cap``/``val_cap``.
        seed: Random seed; the split is deterministic for a given seed.

    Returns:
        ``{"train": idx, "val": idx, "test": idx}`` with integer position arrays.

    Raises:
        ValueError: On missing labels, invalid fractions, negative or
            non-integer caps, or conflicting caps.

    Example:
        >>> labels = ["B"] * 10 + ["T"] * 20
        >>> split = split_by_label(labels, train_fraction=0.6, val_fraction=0.2, seed=0)
        >>> {name: len(idx) for name, idx in split.items()}
        {'train': 18, 'val': 6, 'test': 6}
        >>> capped = split_by_label(labels, train_fraction=0.6, val_fraction=0.2, train_cap=4)
        >>> len(capped["train"]), len(capped["test"])   # 4 per label; the overflow goes to test
        (8, 16)
        >>> val_capped = split_by_label(labels, train_fraction=0.6, val_fraction=0.2, val_cap=1)
        >>> len(val_capped["train"]), len(val_capped["val"]), len(val_capped["test"])
        (18, 2, 10)
    """
    labels = np.asarray(labels)
    for name, cap in (("train_cap", train_cap), ("val_cap", val_cap), ("max_per_label", max_per_label)):
        # a negative cap would slice from the end of the shuffled indices and make the splits overlap
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 0):
            raise ValueError(f"{name} must be a non-negative integer or None, got {cap!r}")
    if max_per_label is not None and (train_cap is not None or val_cap is not None):
        raise ValueError("choose a pool cap (max_per_label) or separate train/validation caps, not both")
    if pd.isna(labels).any():
        raise ValueError("handle missing stratification labels explicitly before splitting")
    if train_fraction <= 0 or val_fraction < 0 or train_fraction + val_fraction >= 1:
        raise ValueError("require train_fraction > 0, val_fraction >= 0 and train_fraction + val_fraction < 1")
    rng = np.random.default_rng(seed)
    result = {key: [] for key in ("train", "val", "test")}
    for label in pd.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        used = len(idx) if max_per_label is None else min(len(idx), int(max_per_label))
        # region boundaries are taken from the *uncapped* fractions so that a capped
        # region's overflow falls through to test instead of shifting into val
        ntr_full = int(used * train_fraction)
        nva_full = int(used * val_fraction)
        ntr = ntr_full if train_cap is None else min(ntr_full, int(train_cap))
        nva = nva_full if val_cap is None else min(nva_full, int(val_cap))
        result["train"].extend(idx[:ntr])
        result["val"].extend(idx[ntr_full:ntr_full + nva])
        result["test"].extend(idx[ntr:ntr_full])
        result["test"].extend(idx[ntr_full + nva:])
    return {key: np.asarray(values, dtype=int) for key, values in result.items()}
