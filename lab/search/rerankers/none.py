from __future__ import annotations

from lab.common.types import Hit
from lab.search.rerankers.interface import Reranker


class NoRerank(Reranker):
    """Identity stage: keeps the first-stage order. CrossEncoderReranker lands Thursday."""

    name = "none"

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        return hits[:k]
