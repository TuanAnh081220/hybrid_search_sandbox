from __future__ import annotations

import faiss
import numpy as np

from lab.common.types import Hit
from lab.search.retrievers.vector_stores.interface import VectorStore


class FaissStore(VectorStore):
    """In-process FAISS index over normalized vectors (inner product = cosine).

    index="flat" is exact brute force, right for corpora under ~100k docs.
    index="hnsw" is an approximate graph index: faster on big corpora, may
    miss a few true neighbours.
    """

    name = "faiss"

    def __init__(self, index: str = "flat", hnsw_m: int = 32, ef_search: int = 128):
        self.kind, self.hnsw_m, self.ef_search = index, hnsw_m, ef_search
        self.index_: faiss.Index | None = None
        self.ids: list[str] = []

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        dim = vectors.shape[1]
        if self.kind == "flat":
            self.index_ = faiss.IndexFlatIP(dim)
        elif self.kind == "hnsw":
            self.index_ = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index_.hnsw.efSearch = self.ef_search
        else:
            raise ValueError(f"unknown faiss index {self.kind!r}")
        self.index_.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.ids = list(ids)

    def search(self, vectors: np.ndarray, k: int) -> list[list[Hit]]:
        assert self.index_ is not None, "call add() first"
        scores, idx = self.index_.search(vectors, min(k, len(self.ids)))
        return [
            [Hit(self.ids[i], float(s)) for i, s in zip(row_i, row_s) if i >= 0]
            for row_i, row_s in zip(idx, scores)
        ]
