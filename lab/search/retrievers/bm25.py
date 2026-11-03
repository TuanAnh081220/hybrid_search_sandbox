"""Sparse lexical retrieval with BM25 (bm25s library).

BM25 scores a doc by summing, over query terms, IDF(term) * a saturated
term frequency. k1 controls how fast repeated terms stop adding score; b
controls how much long docs are penalized.
"""
from __future__ import annotations

import bm25s
import Stemmer

from lab.common.types import Doc, Hit
from lab.search.retrievers.interface import Retriever


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 0.9, b: float = 0.4, method: str = "lucene"):
        # k1=0.9, b=0.4 are the Anserini/Pyserini defaults used in most BEIR baselines.
        self.k1, self.b, self.method = k1, b, method
        self.stemmer = Stemmer.Stemmer("english")
        self.model: bm25s.BM25 | None = None
        self.doc_ids: list[str] = []

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def index(self, corpus: list[Doc]) -> None:
        self.doc_ids = [d.doc_id for d in corpus]
        self.model = bm25s.BM25(k1=self.k1, b=self.b, method=self.method)
        self.model.index(self._tokenize([d.full_text for d in corpus]), show_progress=False)

    def search(self, query: str, k: int) -> list[Hit]:
        assert self.model is not None, "call index() first"
        k = min(k, len(self.doc_ids))
        idx, scores = self.model.retrieve(self._tokenize([query]), k=k, show_progress=False)
        return [Hit(self.doc_ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if s > 0]
