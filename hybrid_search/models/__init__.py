"""Interfaces and data types, one file per domain.

Implementations live next to their domain (retrieval/, fusion/, rerank/);
phase 2 adds e.g. models/agent.py and models/generator.py here.

A dense retriever is itself two swappable parts: an Embedder (which model
makes the vectors) and a VectorStore (where they live and how they are
searched). Changing vector DB means changing only the store.
"""

from hybrid_search.models.embedder import Embedder
from hybrid_search.models.fuser import Fuser
from hybrid_search.models.reranker import Reranker
from hybrid_search.models.retriever import Retriever
from hybrid_search.models.types import Doc, Hit
from hybrid_search.models.vector_store import VectorStore

__all__ = ["Doc", "Embedder", "Fuser", "Hit", "Reranker", "Retriever", "VectorStore"]
