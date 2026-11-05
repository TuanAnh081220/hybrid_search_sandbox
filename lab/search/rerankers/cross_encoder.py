"""Cross-encoder reranking: read the query and each top document together.

`reorder` holds the rule for what happens to the list. The live path
(`CrossEncoderReranker.rerank`) and the offline path (`rerank_offline.py`) both
call it, so they cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from lab.common.types import Doc, Hit
from lab.search.rerankers.interface import Reranker


def reorder(hits: list[Hit], scores: Sequence[float], depth: int, k: int) -> list[Hit]:
    """Sort the first `depth` hits by `scores` (one per hit, in hit order) and
    keep everything below them in its old order. Depth 0 returns the input.

    Tail scores are rewritten to sit below the lowest new score. Evaluation and
    the saved files order documents by score, and cross-encoder scores are not
    on the same scale as first-stage ones, so an old tail score could otherwise
    jump above the reranked documents.
    """
    head = hits[:depth]
    if not head:
        return hits[:k]
    if len(scores) != len(head):
        raise ValueError(f"got {len(scores)} scores for {len(head)} hits")
    # Ties keep the first-stage order.
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    out = [Hit(head[i].doc_id, float(scores[i])) for i in order]
    floor = out[-1].score
    out += [Hit(h.doc_id, floor - i) for i, h in enumerate(hits[depth:k], 1)]
    return out[:k]


class CrossEncoderReranker(Reranker):
    name = "cross_encoder"

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        depth: int = 100,
        batch_size: int = 32,
        max_length: int = 512,
        device: str | None = None,
    ):
        self.model_name = model
        self.depth = depth
        self.batch_size = batch_size
        self.max_length = max_length
        # Raw scores, not squashed to 0-1: squashing makes top documents tie
        # once scores are rounded in the saved files.
        self.model = CrossEncoder(model, max_length=max_length, device=device,
                                  activation_fn=torch.nn.Identity())
        self.texts: dict[str, str] = {}

    def index(self, corpus: list[Doc]) -> None:
        self.texts = {d.doc_id: d.full_text for d in corpus}

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """One relevance score per (query, document id) pair."""
        if not pairs:
            return np.empty(0)
        return self.model.predict([(q, self.texts[d]) for q, d in pairs],
                                  batch_size=self.batch_size, show_progress_bar=False)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        scores = self.score_pairs([(query, h.doc_id) for h in hits[:self.depth]])
        return reorder(hits, scores, self.depth, k)
