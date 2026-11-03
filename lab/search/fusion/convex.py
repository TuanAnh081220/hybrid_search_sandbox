"""Convex combination of normalized scores (Bruch et al., TOIS 2023).

    score(d) = (1 - alpha) * norm(list0)(d) + alpha * norm(list1)(d)

With BM25 as list 0 and dense as list 1, alpha is the dense weight:
alpha = 0 is pure BM25, alpha = 1 is pure dense. Unlike RRF it uses how
confident each retriever was, but alpha must be tuned.

A doc found by only one retriever gets the other list's floor: just below
that list's lowest normalized score ("ranked below everything that list
returned"; see normalize.py). Treating it as z = 0 would wrongly call it
average, and using exactly the minimum would tie it with the last doc the
retriever did find.
"""

from __future__ import annotations

import numpy as np

from lab.common.types import Hit
from lab.search.fusion.interface import Fuser
from lab.search.fusion.normalize import NORMALIZERS


class Convex(Fuser):
    name = "convex"

    def __init__(self, alpha: float = 0.5, norm: str = "minmax"):
        if norm not in NORMALIZERS:
            raise ValueError(f"unknown norm {norm!r}; known: {sorted(NORMALIZERS)}")
        self.alpha, self.norm = alpha, norm

    def fuse(self, lists: list[list[Hit]], k: int) -> list[Hit]:
        if len(lists) != 2:
            raise ValueError(f"convex fusion takes exactly 2 lists, got {len(lists)}")
        normalize = NORMALIZERS[self.norm]
        weights = (1 - self.alpha, self.alpha)

        normed: list[dict[str, float]] = []
        floors: list[float] = []
        for hits in lists:
            if not hits:
                normed.append({})
                floors.append(0.0)
                continue
            s, floor = normalize(np.array([h.score for h in hits], dtype=np.float64))
            normed.append({h.doc_id: float(v) for h, v in zip(hits, s)})
            floors.append(floor)

        docs = set(normed[0]) | set(normed[1])
        scores = {
            d: sum(w * n.get(d, f) for w, n, f in zip(weights, normed, floors))
            for d in docs
        }
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [Hit(d, s) for d, s in ranked[:k]]
