"""Reciprocal rank fusion (Cormack et al., SIGIR 2009).

Each list gives a doc a vote of 1 / (k + rank), ranks starting at 1; a doc
missing from a list gets no vote from it. Votes are summed and sorted.

Only positions matter, never scores, so there is no scale problem and
nothing to tune on labels. k sets how much the top of a list dominates: with
k = 60, rank 1 is worth 1/61 and rank 10 is worth 1/70 (agreement between
lists decides); with k = 1, rank 1 is worth 1/2 and rank 10 is worth 1/11
(one list's top pick decides).
"""

from __future__ import annotations

from collections import defaultdict

from lab.common.types import Hit
from lab.search.fusion.interface import Fuser


class RRF(Fuser):
    name = "rrf"

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, lists: list[list[Hit]], k: int) -> list[Hit]:
        scores: dict[str, float] = defaultdict(float)
        for hits in lists:
            for rank, h in enumerate(hits, 1):
                scores[h.doc_id] += 1.0 / (self.k + rank)
        # Ties broken by doc_id so results are deterministic.
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [Hit(d, s) for d, s in ranked[:k]]
