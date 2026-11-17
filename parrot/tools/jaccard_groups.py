"""Exact binary k-mer Jaccard components for opt-in nested-CV grouping."""

from collections.abc import Sequence
import numbers

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]


def component_labels(sequences: Sequence[str], k: int = 3, threshold: float = .3,
                     batch_size: int = 128) -> np.ndarray:
    """Return each component's minimum row index; retain every row and bound pairwise working memory.

    Each sequence is represented by its set of distinct, overlapping k-mers.
    An edge requires intersection / union >= threshold. Empty sets have no
    similarity edges; the caller separately merges exact duplicate sequences.
    This composition-based criterion is distinct from alignment-based homology.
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
