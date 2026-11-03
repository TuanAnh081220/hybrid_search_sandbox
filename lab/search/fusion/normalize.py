"""Per-query score normalization, used before combining scores.

BM25 scores run from ~0 to 20+, cosine scores from ~0.5 to 0.9; added raw,
BM25 would decide everything. Each list is normalized on its own.

Each normalizer returns (normalized scores, floor). The floor is the score a
doc gets from a list it is missing from: strictly below everything that list
returned, so a doc a retriever did not find never ties with one it did.
"""

from __future__ import annotations

import numpy as np

# Tiny gap below a list's minimum. Small enough to change no ordering except
# ties between "last doc the retriever found" and "docs it did not find".
EPS = 1e-6


def minmax(scores: np.ndarray) -> tuple[np.ndarray, float]:
    """(s - min) / (max - min): maps the list onto [0, 1]. One extreme top score
    squeezes everything else toward 0."""
    lo, hi = scores.min(), scores.max()
    if hi == lo:  # one hit, or all tied: every found doc beats every missing one
        return np.ones_like(scores), 0.0
    return (scores - lo) / (hi - lo), -EPS


def zscore(scores: np.ndarray) -> tuple[np.ndarray, float]:
    """(s - mean) / std: centers at 0 with unit spread. Less sensitive to one
    outlier, but depends on list depth, so keep depth fixed."""
    std = scores.std()
    if std == 0:
        return np.zeros_like(scores), -1.0
    z = (scores - scores.mean()) / std
    return z, float(z.min()) - EPS


NORMALIZERS = {"minmax": minmax, "zscore": zscore}
