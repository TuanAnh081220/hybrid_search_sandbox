"""The agent's search tool: phase 1's Searcher plus an id-to-text lookup.

Hits carry only doc ids and scores; the agent must read the paragraphs, so
the tool maps ids back to Docs. One lock around search: FAISS and the
embedding model are not guaranteed thread-safe, and a search (~20 ms) is
tiny next to an LLM call (seconds), so several agents can share one tool.
"""

from __future__ import annotations

import threading
import time

from lab.common.types import Doc
from lab.search.searcher import Searcher

SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the Wikipedia paragraph collection. Returns the top paragraphs with their titles.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A short search query for one fact."}},
            "required": ["query"],
        },
    },
}

FINISH_SPEC = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Give the final short answer and stop.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string", "description": "Short answer: entity, name, date, number, or yes/no."}},
            "required": ["answer"],
        },
    },
}


class SearchTool:
    def __init__(self, searcher: Searcher | None, corpus: list[Doc], top_k: int = 5):
        self.searcher = searcher
        self.by_id = {d.doc_id: d for d in corpus}
        self.top_k = top_k
        self._lock = threading.Lock()

    def __call__(self, query: str, top_k: int | None = None) -> list[Doc]:
        return self.timed(query, top_k)[0]

    def timed(self, query: str, top_k: int | None = None) -> tuple[list[Doc], float]:
        """The paragraphs and the seconds the search took, not counting the wait for the lock."""
        assert self.searcher is not None, "this tool has no searcher (lookup only)"
        with self._lock:
            t0 = time.perf_counter()
            hits = self.searcher.search(query, top_k or self.top_k)
            seconds = time.perf_counter() - t0
        return [self.by_id[h.doc_id] for h in hits], seconds

    def docs(self, ids: list[str]) -> list[Doc]:
        return [self.by_id[i] for i in ids]


def format_docs(docs: list[Doc]) -> str:
    if not docs:
        return "(no paragraphs found)"
    return "\n\n".join(f"[{i}] {d.title}\n{d.text}" for i, d in enumerate(docs, 1))
