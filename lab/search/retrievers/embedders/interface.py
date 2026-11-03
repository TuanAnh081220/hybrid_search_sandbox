from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Turns text into vectors (sentence-transformers today; an API or a
    vLLM embedding server later). Vectors come back L2-normalized."""

    name: str = "embedder"

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @property
    def cache_key(self) -> str:
        """Identifies the vector space, so cached doc vectors are reused only
        by the same model."""
        return self.name

    @abstractmethod
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
