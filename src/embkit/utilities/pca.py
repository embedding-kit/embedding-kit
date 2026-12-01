from pathlib import Path
import logging
from typing import Iterator, List, Tuple
from ..files import LargeCsvReader
import numpy as np
import faiss
import pandas as pd

logger = logging.getLogger(__name__)

# Rows projected per step. Streaming only helps if peak memory tracks a chunk rather
# than the whole matrix, so this is a fixed row count and does not scale with the file.
DEFAULT_PCA_CHUNK_SIZE = 8192

# Rows used to fit the rotation. faiss refits (rather than accumulates) on every
# ``PCAMatrix.train`` call, so the matrix is trained once on a bounded sample and
# then applied to the file in chunks.
DEFAULT_PCA_TRAIN_ROWS = 65536


def _iter_rows(csvfile: LargeCsvReader) -> Iterator[Tuple[str, np.ndarray]]:
    """
    Yield ``(key, values)`` for every data row, one row at a time.

    Rows are fetched with :meth:`LargeCsvReader.get` rather than
    :meth:`LargeCsvReader.read`: ``read`` drops the first field of each row, which
    silently loses a data column when the file's header line starts with an empty
    cell (the usual way a labelled matrix is written).
    """
    keys = list(csvfile._index.keys())
    with csvfile:
        for key in keys:
            row = csvfile.get(key)
            # the first field is the key column, which is not part of the matrix
            yield key, np.asarray(list(row)[1:], dtype=np.float32)


def run_pca(input_file: Path | str, pca_size: int, output_file: Path | str | None = None,
            chunk_size: int = DEFAULT_PCA_CHUNK_SIZE,
            train_rows: int = DEFAULT_PCA_TRAIN_ROWS) -> pd.DataFrame:
    """
    Runs PCA on the data from the input file and optionally saves the result.

    The matrix is never materialized in full: the rotation is fitted on the first
    ``train_rows`` rows and then applied to the file ``chunk_size`` rows at a time,
    so peak memory tracks one chunk plus the (much narrower) projected result.

    Args:
        input_file (Path | str): Path to the input CSV file.
        pca_size (int): Number of principal components to keep.
        output_file (Path | str | None): Optional path to save the PCA result as a CSV file.
        chunk_size (int): Rows projected per step; must be a positive integer.
        train_rows (int): Maximum rows used to fit the PCA rotation; must be a
            positive integer. More rows give a better estimate of the covariance.
    Returns:
        pd.DataFrame: DataFrame containing the PCA-transformed data.
    Raises:
        ValueError: If the caps are not positive integers, if ``pca_size`` exceeds
            the number of data columns, or if the file holds no data rows.
    """
    # chunk_size / train_rows are validated before the reader is built so a bad cap
    # reports the cap rather than whatever the file happens to contain
    chunk_size, train_rows = int(chunk_size), int(train_rows)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
    if train_rows < 1:
        raise ValueError(f"train_rows must be a positive integer, got {train_rows}")

    csvfile: LargeCsvReader = LargeCsvReader(input_file, sep="\t",
                             index_column=0, skip_header=False,
                             cache_size=128)
    # shape counts the key column, which is not part of the matrix
    n_features = csvfile.shape[1] - 1
    if pca_size > n_features:
        raise ValueError(f"pca_size {pca_size} exceeds the number of data columns ({n_features})")

    logger.info("Training PCA matrix on up to %d rows", train_rows)
    names: List[str] = []
    sample: List[np.ndarray] = []
    rows = _iter_rows(csvfile)
    for key, values in rows:
        names.append(key)
        if len(sample) < train_rows:
            sample.append(values)
    total_rows = len(names)
    if not sample:
        raise ValueError(f"no data rows found in '{input_file}'")

    mat = faiss.PCAMatrix(n_features, pca_size)
    mat.train(np.vstack(sample))
    del sample

    logger.info("Applying PCA matrix in %d-row chunks", chunk_size)
    blocks: List[np.ndarray] = []
    buffer: List[np.ndarray] = []
    for _, values in _iter_rows(csvfile):
        buffer.append(values)
        if len(buffer) >= chunk_size:
            blocks.append(np.asarray(mat.apply(np.vstack(buffer))))
            buffer.clear()
    if buffer:
        blocks.append(np.asarray(mat.apply(np.vstack(buffer))))

    data_pca = np.vstack(blocks) if blocks else np.empty((0, pca_size), dtype=np.float32)
    logger.info("PCA applied to %d rows", total_rows)

    df = pd.DataFrame(data_pca, index=names)
    if output_file is not None:
        df.to_csv(output_file, sep="\t")
    return df
