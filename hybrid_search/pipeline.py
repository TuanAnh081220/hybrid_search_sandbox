"""Wires stages together and builds them from a config dict."""

from __future__ import annotations

from typing import Any

from hybrid_search.models import Fuser, Hit, Reranker, Retriever
from hybrid_search.registry import FUSERS, RERANKERS, RETRIEVERS
from hybrid_search.rerank.none import NoRerank


class Pipeline:
    def __init__(
        self,
        retrievers: list[Retriever],
        fuser: Fuser | None = None,
        reranker: Reranker | None = None,
        first_stage_k: int = 1000,
    ):
        if len(retrievers) > 1 and fuser is None:
            raise ValueError("several retrievers need a fuser")
        self.retrievers = retrievers
        self.fuser = fuser
        self.reranker = reranker or NoRerank()
        self.first_stage_k = first_stage_k

    def search(self, query: str, k: int = 10) -> list[Hit]:
        runs = [r.search(query, self.first_stage_k) for r in self.retrievers]
        hits = self.fuser.fuse(runs, self.first_stage_k) if self.fuser else runs[0]
        return self.reranker.rerank(query, hits, k)


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    return Pipeline(
        retrievers=[RETRIEVERS.build(r) for r in cfg["retrievers"]],
        fuser=FUSERS.build(cfg["fuser"]) if cfg.get("fuser") else None,
        reranker=RERANKERS.build(cfg["reranker"]) if cfg.get("reranker") else None,
        first_stage_k=cfg.get("first_stage_k", 1000),
    )
