from __future__ import annotations

import numpy as np

from lab.common.types import Hit
from lab.search.retrievers.vector_stores.interface import VectorStore


class NumpyStore(VectorStore):
    """Brute-force dot product in NumPy, no dependencies.

    A reference store: it should return the same ranking as FaissStore(flat),
    which makes it a quick check that a new backend is wired correctly.
    """

    name = "numpy"

    def __init__(self):
        self.matrix: np.ndarray | None = None
        self.ids: list[str] = []

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        self.matrix = np.asarray(vectors, dtype=np.float32)
        self.ids = list(ids)

    def search(self, vectors: np.ndarray, k: int) -> list[list[Hit]]:
        assert self.matrix is not None, "call add() first"
        k = min(k, len(self.ids))
        sims = vectors @ self.matrix.T
        out = []
        for row in sims:
            top = np.argpartition(-row, k - 1)[:k]
            top = top[np.argsort(-row[top])]
            out.append([Hit(self.ids[i], float(row[i])) for i in top])
        return out
