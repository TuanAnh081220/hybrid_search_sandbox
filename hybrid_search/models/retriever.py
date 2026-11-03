from __future__ import annotations

from abc import ABC, abstractmethod

from hybrid_search.models.types import Doc, Hit


class Retriever(ABC):
    """First stage: finds candidates in the whole corpus (BM25, dense)."""

    name: str = "retriever"

    @abstractmethod
    def index(self, corpus: list[Doc]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int) -> list[Hit]: ...
