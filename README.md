# Hybrid search sandbox

Phase 1: BM25 + dense retrieval, fusion, and cross-encoder reranking on BEIR
SciFact and NFCorpus. CPU-only, no LLM. Every stage sits behind a small
interface, so phase 2 can plug in an LLM reranker, generation and agents
without a rewrite.

## Quick start

```bash
uv sync
uv run python run.py configs/bm25.yaml      # -> runs/<dataset>/bm25.trec
uv run python run.py configs/dense.yaml     # -> runs/<dataset>/dense.trec
uv run python evaluate.py                   # -> results.csv
```

## How a query flows

```
query ─┬─> Retriever (BM25) ──┐
       └─> Retriever (dense) ─┴─> Fuser (RRF / convex) ─> Reranker (cross-encoder) ─> top 10
```

Each box is a class picked by `type:` in a YAML config. A single-retriever
config skips the fuser; no reranker means the first-stage order is kept.

## Repo map

| Path | What it does |
|---|---|
| `hybrid_search/base.py` | The contracts. `Doc` and `Hit` (doc id + score) are the data passed between stages. `Retriever`, `Fuser`, `Reranker` are the pipeline stages; `Embedder` and `VectorStore` are the two halves of a dense retriever. |
| `hybrid_search/registry.py` | Maps a config `type` to a class (`"faiss"` -> `FaissStore`). Imports lazily, so torch and FAISS load only when used. A new provider is one line here, or a `"module:Class"` path in the YAML. |
| `hybrid_search/pipeline.py` | `Pipeline` runs retrievers, then the fuser, then the reranker. `build_pipeline(cfg)` builds one from a config dict. |
| `hybrid_search/data/load_beir.py` | Downloads a BEIR dataset from Hugging Face: corpus, test queries, and qrels (the human relevance labels). |
| `hybrid_search/retrieval/bm25.py` | Lexical search with `bm25s`: stems words, drops stopwords, scores exact term matches. |
| `hybrid_search/retrieval/dense.py` | Dense search: embeds docs once (cached in `indexes/`), embeds each query, asks the vector store for the nearest docs. |
| `hybrid_search/retrieval/embedders.py` | `SentenceTransformerEmbedder`: bge-small by default, adds bge's query prefix, normalizes vectors, uses MPS on Apple Silicon. |
| `hybrid_search/retrieval/stores/` | Vector stores. `faiss_store.py` (exact `flat` or approximate `hnsw`) and `numpy_store.py` (brute force, a reference to check a new backend against). |
| `hybrid_search/fusion/` | Empty until Wednesday: RRF and convex combination. |
| `hybrid_search/rerank/` | `NoRerank` today; the cross-encoder lands Thursday. |
| `hybrid_search/runio.py` | Reads and writes TREC run files (`qid Q0 doc rank score tag`) plus a `.json` with timings. |
| `run.py` | Config -> run file. Indexes the corpus, searches each test query one at a time, records latency. |
| `evaluate.py` | Run files -> `results.csv`: nDCG@10, Recall@100, MRR@10 via `ranx`, plus latency. |
| `configs/` | One YAML per experiment. `dense_numpy.yaml` shows a vector DB swap. |
| `results.csv` | Metrics per dataset and run, committed so the numbers have history. |
| `runs/`, `indexes/` | Cached run files and doc vectors (gitignored, rebuilt by `run.py`). |

## Why run files

Every search result is saved to disk. Fusion and reranking then read cached
runs instead of searching again, which makes parameter sweeps cheap and keeps
each experiment reproducible.

## Metrics

- **nDCG@10**: are the relevant docs near the top of the first 10? Graded, rank-weighted. The headline number.
- **Recall@100**: what share of the relevant docs appear anywhere in the top 100? This caps what a reranker over the top 100 can achieve.
- **MRR@10**: how high is the first relevant doc?
