"""Config "type" -> class, for every swappable component.

Each registry maps a short name to "module:Class" and imports lazily, so
FAISS or torch only load when a config uses them. To add a provider:

  1. write a class that implements the interface in base.py
  2. add one line to the matching registry below
     (or skip this and put "my_pkg.my_module:MyClass" as the type in a config)

then pick it in YAML, e.g. `store: {type: qdrant, url: ...}`.
"""
from __future__ import annotations

import importlib
from typing import Any


class Registry:
    def __init__(self, kind: str, entries: dict[str, str]):
        self.kind = kind
        self.entries = dict(entries)

    def register(self, name: str, target: str) -> None:
        self.entries[name] = target

    def resolve(self, type_: str) -> type:
        target = self.entries.get(type_, type_)
        if ":" not in target:
            raise ValueError(f"unknown {self.kind} type {type_!r}; known: {sorted(self.entries)}")
        module, cls = target.split(":")
        return getattr(importlib.import_module(module), cls)

    def build(self, cfg: dict[str, Any]) -> Any:
        cfg = dict(cfg)
        return self.resolve(cfg.pop("type"))(**cfg)


RETRIEVERS = Registry("retriever", {
    "bm25s": "hybrid_search.retrieval.bm25:BM25Retriever",
    "dense": "hybrid_search.retrieval.dense:DenseRetriever",
})

EMBEDDERS = Registry("embedder", {
    "sentence-transformers": "hybrid_search.retrieval.embedders.sbert:SentenceTransformerEmbedder",
})

VECTOR_STORES = Registry("vector store", {
    "faiss": "hybrid_search.retrieval.stores.faiss_store:FaissStore",
    "numpy": "hybrid_search.retrieval.stores.numpy_store:NumpyStore",
})

FUSERS = Registry("fuser", {})          # rrf, convex land Wednesday

RERANKERS = Registry("reranker", {
    "none": "hybrid_search.rerank.none:NoRerank",
})
