"""Exact binary k-mer Jaccard components for opt-in nested-CV grouping."""

from collections.abc import Sequence
import numbers

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]


def component_labels(sequences: Sequence[str], k: int = 3, threshold: float = .3,
                     batch_size: int = 128) -> np.ndarray:
    """Group sequences that share many k-mers, directly or through other sequences.

    Each sequence is represented by the set of its distinct, overlapping k-mers.
    Two sequences are linked if the k-mers they share are at least `threshold` of
    all the k-mers either has (their Jaccard index). A sequence shorter than `k`
    has none, so it is linked to nothing; the caller merges identical sequences
    separately. This compares composition, and is not a test of homology.

    Parameters
    ----------
    sequences : Sequence[str]
        The sequences. Upper and lower case count as the same.
    k : int
        Length of the k-mers, from 1 to 8.
    threshold : float
        Smallest Jaccard index that links two sequences, above 0 and up to 1.
    batch_size : int
        Sequences compared with all others at a time, which limits the memory used.

    Returns
    -------
    np.ndarray
        Group of each sequence, named by the index of the group's first sequence.

    Raises
    ------
    ValueError
        If `k`, `threshold` or `batch_size` is out of range.
    """
    if isinstance(k, bool) or not isinstance(k, numbers.Integral) or not 1 <= k <= 8:
        raise ValueError('--jaccard-k must be an integer between 1 and 8')
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('--jaccard-threshold must be finite and in (0,1]')
    if batch_size < 1:
        raise ValueError('Jaccard query batch size must be positive')
    vocabulary: dict[str, int] = {}
    indices, indptr = [], [0]
    for sequence in sequences:
        sequence = sequence.upper()
        words = {sequence[start:start+k] for start in range(len(sequence)-k+1)}
        indices.extend(sorted(vocabulary.setdefault(word, len(vocabulary)) for word in sorted(words)))
        indptr.append(len(indices))
    matrix = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, indptr),
                         shape=(len(sequences), len(vocabulary)))
    counts = np.diff(indptr)
    parent = np.arange(len(sequences))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    for start in range(0, len(sequences), batch_size):
        shared = (matrix[start:start+batch_size] @ matrix.T).tocoo()
        query, target = shared.row + start, shared.col
        union = counts[query] + counts[target] - shared.data
        selected = (target < query) & (shared.data / union >= threshold)
        for first, second in zip(query[selected], target[selected], strict=True):
            a, b = root(int(first)), root(int(second))
            parent[max(a, b)] = min(a, b)
    return np.asarray([root(index) for index in range(len(sequences))])
