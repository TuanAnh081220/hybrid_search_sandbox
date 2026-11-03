from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from lab.search.retrievers.embedders.interface import Embedder


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        # bge models expect this prefix on queries (not docs) for retrieval.
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        doc_prefix: str = "",
        batch_size: int = 64,
        device: str | None = None,
    ):
        self.model_name = model
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.batch_size = batch_size
        self.model = SentenceTransformer(model, device=device or _default_device())

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    @property
    def cache_key(self) -> str:
        return f"st__{self.model_name.replace('/', '__')}"

    def _encode(self, texts: list[str], progress: bool) -> np.ndarray:
        # normalize -> inner product == cosine similarity
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=progress,
        ).astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts], progress=False)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.doc_prefix + t for t in texts], progress=True)
