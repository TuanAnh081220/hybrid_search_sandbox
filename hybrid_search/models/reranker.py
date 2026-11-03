from __future__ import annotations

from abc import ABC, abstractmethod

from hybrid_search.models.types import Hit


class Reranker(ABC):
    """Second stage: rescores a short candidate list with a costlier model
    (cross-encoder; an LLM in phase 2)."""

    name: str = "reranker"

    @abstractmethod
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...
