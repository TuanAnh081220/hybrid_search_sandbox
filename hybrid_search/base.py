"""Core types and the three stage interfaces.

Every stage reads and returns plain ranked lists of Hit, so stages compose
freely: Retriever -> (Fuser) -> Reranker. Phase 2 adds new implementations
(LLMReranker, a query rewriter) behind these same interfaces.

A dense retriever is itself two swappable parts: an Embedder (which model
makes the vectors) and a VectorStore (where they live and how they are
searched). Changing vector DB means changing only the store.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        # BEIR convention: title and body are searched together.
        return f"{self.title} {self.text}".strip()


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


class Retriever(ABC):
    """First stage: finds candidates in the whole corpus (BM25, dense)."""

    name: str = "retriever"

    @abstractmethod
    def index(self, corpus: list[Doc]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int) -> list[Hit]: ...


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


class VectorStore(ABC):
    """Holds doc vectors and finds nearest neighbours (FAISS, NumPy today;
    Qdrant, Chroma, LanceDB, pgvector would be new subclasses)."""

    name: str = "store"

    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vectors: np.ndarray, k: int) -> list[list[Hit]]:
        """One ranked list per query vector, highest similarity first."""


class Fuser(ABC):
    """Merges several ranked lists into one (RRF, convex combination)."""

    name: str = "fuser"

    @abstractmethod
    def fuse(self, runs: list[list[Hit]], k: int) -> list[Hit]: ...


class Reranker(ABC):
    """Second stage: rescores a short candidate list with a costlier model."""

    name: str = "reranker"

    @abstractmethod
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...
