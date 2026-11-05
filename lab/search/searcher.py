"""The search flow: retrievers -> fusion -> reranker, built from a config."""

from __future__ import annotations

from typing import Any

from lab.common.types import Doc, Hit
from lab.search.fusion.interface import Fuser
from lab.search.registry import FUSERS, RERANKERS, RETRIEVERS
from lab.search.rerankers.interface import Reranker
from lab.search.rerankers.none import NoRerank
from lab.search.retrievers.interface import Retriever


class Searcher:
    """One search setup. `search(query)` is also what an agent calls as a tool."""

    def __init__(
        self,
        retrievers: list[Retriever],
        fusion: Fuser | None = None,
        reranker: Reranker | None = None,
        num_candidates: int = 1000,
    ):
        if len(retrievers) > 1 and fusion is None:
            raise ValueError("several retrievers need a fusion method")
        self.retrievers = retrievers
        self.fusion = fusion
        self.reranker = reranker or NoRerank()
        # How many docs each retriever returns before fusion and reranking.
        self.num_candidates = num_candidates

    def index(self, corpus: list[Doc]) -> None:
        for r in self.retrievers:
            r.index(corpus)
        self.reranker.index(corpus)

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        candidates = [r.search(query, self.num_candidates) for r in self.retrievers]
        hits = self.fusion.fuse(candidates, self.num_candidates) if self.fusion else candidates[0]
        return self.reranker.rerank(query, hits, top_k)


def build_searcher(cfg: dict[str, Any]) -> Searcher:
    return Searcher(
        retrievers=[RETRIEVERS.build(r) for r in cfg["retrievers"]],
        fusion=FUSERS.build(cfg["fusion"]) if cfg.get("fusion") else None,
        reranker=RERANKERS.build(cfg["reranker"]) if cfg.get("reranker") else None,
        num_candidates=cfg.get("num_candidates", 1000),
    )
