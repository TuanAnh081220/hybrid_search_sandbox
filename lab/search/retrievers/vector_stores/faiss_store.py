from __future__ import annotations

import faiss
import numpy as np

from lab.common.types import Hit
from lab.search.retrievers.vector_stores.interface import VectorStore


class FaissStore(VectorStore):
    """In-process FAISS index over normalized vectors (inner product = cosine).

    index="flat" is exact brute force, right for corpora under ~100k docs.
    index="hnsw" is an approximate graph index: faster on big corpora, may
    miss a few true neighbours. hnsw_m = links per node, ef_construction =
    how hard the build searches for them, ef_search = how many candidates a
    query keeps (the speed/recall knob).
    index="ivf" clusters the vectors into nlist cells and searches only the
    nprobe nearest cells (nlist=None picks 4 * sqrt(n)).
    """

    name = "faiss"

    def __init__(self, index: str = "flat", hnsw_m: int = 32, ef_search: int = 128,
                 ef_construction: int = 40, nlist: int | None = None, nprobe: int = 8):
        self.kind, self.hnsw_m, self.ef_search = index, hnsw_m, ef_search
        self.ef_construction, self.nlist, self.nprobe = ef_construction, nlist, nprobe
        self.index_: faiss.Index | None = None
        self.ids: list[str] = []

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        dim = vectors.shape[1]
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.kind == "flat":
            self.index_ = faiss.IndexFlatIP(dim)
        elif self.kind == "hnsw":
            self.index_ = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index_.hnsw.efConstruction = self.ef_construction
            self.index_.hnsw.efSearch = self.ef_search
        elif self.kind == "ivf":
            nlist = self.nlist or max(1, int(4 * len(vectors) ** 0.5))
            self.quantizer_ = faiss.IndexFlatIP(dim)  # keep a reference: the IVF index points at it
            self.index_ = faiss.IndexIVFFlat(self.quantizer_, dim, nlist,
                                             faiss.METRIC_INNER_PRODUCT)
            self.index_.train(vectors)
            self.index_.nprobe = self.nprobe
        else:
            raise ValueError(f"unknown faiss index {self.kind!r}")
        self.index_.add(vectors)
        self.ids = list(ids)

    def set_search_param(self, value: int) -> None:
        """Change the query-time knob (efSearch or nprobe) without rebuilding."""
        if self.kind == "hnsw":
            self.ef_search = self.index_.hnsw.efSearch = value
        elif self.kind == "ivf":
            self.nprobe = self.index_.nprobe = value

    def search(self, vectors: np.ndarray, k: int) -> list[list[Hit]]:
        assert self.index_ is not None, "call add() first"
        scores, idx = self.index_.search(vectors, min(k, len(self.ids)))
        return [
            [Hit(self.ids[i], float(s)) for i, s in zip(row_i, row_s) if i >= 0]
            for row_i, row_s in zip(idx, scores)
        ]
