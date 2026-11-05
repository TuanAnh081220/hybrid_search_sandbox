"""Every swappable search component, by the `type:` a config uses.

To add an option: implement the interface.py in its folder, put the class
next to its siblings, add one line here, then pick it in a config.
"""

from lab.common.registry import Registry

_S = "lab.search"

RETRIEVERS = Registry("retriever", {
    "bm25s": f"{_S}.retrievers.bm25:BM25Retriever",
    "dense": f"{_S}.retrievers.dense:DenseRetriever",
})

EMBEDDERS = Registry("embedder", {
    "sentence-transformers": f"{_S}.retrievers.embedders.sbert:SentenceTransformerEmbedder",
})

VECTOR_STORES = Registry("vector store", {
    "faiss": f"{_S}.retrievers.vector_stores.faiss_store:FaissStore",
    "numpy": f"{_S}.retrievers.vector_stores.numpy_store:NumpyStore",
})

FUSERS = Registry("fusion", {
    "rrf": f"{_S}.fusion.rrf:RRF",
    "convex": f"{_S}.fusion.convex:Convex",
})

RERANKERS = Registry("reranker", {
    "none": f"{_S}.rerankers.none:NoRerank",
    "cross_encoder": f"{_S}.rerankers.cross_encoder:CrossEncoderReranker",
})
