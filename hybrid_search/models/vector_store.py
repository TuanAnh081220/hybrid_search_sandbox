from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from hybrid_search.models.types import Hit


class VectorStore(ABC):
    """Holds doc vectors and finds nearest neighbours (FAISS, NumPy today;
    Qdrant, Chroma, LanceDB, pgvector would be new subclasses)."""

    name: str = "store"

    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vectors: np.ndarray, k: int) -> list[list[Hit]]:
        """One ranked list per query vector, highest similarity first."""
