from __future__ import annotations

from abc import ABC, abstractmethod

from lab.common.types import Doc, Hit


class Reranker(ABC):
    """Second stage: rescores a short candidate list with a costlier model
    (cross-encoder; an LLM in phase 2)."""

    name: str = "reranker"

    def index(self, corpus: list[Doc]) -> None:
        """Called once before searching, for rerankers that need document text.
        First-stage hits carry only ids and scores. A no-op by default."""

    @abstractmethod
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...
