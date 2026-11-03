"""Dense retrieval: a bi-encoder embeds queries and docs separately, then
nearest-neighbour search finds the docs whose vectors are closest.

Because docs are embedded once, ahead of time, search is fast. The price is
that the query and the doc never "see" each other inside the model; a
cross-encoder (the reranker stage) fixes that, at a much higher cost.

The retriever only orchestrates: the Embedder makes vectors, the VectorStore
keeps and searches them. Swap either one in the config.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from lab.common.paths import CACHE
from lab.common.types import Doc, Hit
from lab.search.retrievers.embedders.interface import Embedder
from lab.search.retrievers.interface import Retriever
from lab.search.retrievers.vector_stores.interface import VectorStore
from lab.search.registry import EMBEDDERS, VECTOR_STORES


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(
        self,
        embedder: dict[str, Any] | Embedder | None = None,
        store: dict[str, Any] | VectorStore | None = None,
        cache_dir: str | None = str(CACHE),
    ):
        embedder = embedder or {"type": "sentence-transformers"}
        store = store or {"type": "faiss"}
        self.embedder = EMBEDDERS.build(embedder) if isinstance(embedder, dict) else embedder
        self.store = VECTOR_STORES.build(store) if isinstance(store, dict) else store
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def _cache_path(self, corpus: list[Doc]) -> Path | None:
        # Doc vectors depend on the embedder and corpus, not on the store,
        # so switching vector DB reuses them.
        if self.cache_dir is None:
            return None
        h = hashlib.sha1("".join(d.doc_id for d in corpus).encode()).hexdigest()[:10]
        return self.cache_dir / f"{self.embedder.cache_key}_{h}.npy"

    def index(self, corpus: list[Doc]) -> None:
        path = self._cache_path(corpus)
        if path is not None and path.exists():
            emb = np.load(path)
        else:
            emb = self.embedder.encode_docs([d.full_text for d in corpus])
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, emb)
        self.store.add([d.doc_id for d in corpus], emb)

    def search(self, query: str, k: int) -> list[Hit]:
        return self.store.search(self.embedder.encode_queries([query]), k)[0]
