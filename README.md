# Hybrid search sandbox

Phase 1: BM25 + dense retrieval, fusion, and cross-encoder reranking on BEIR
SciFact and NFCorpus. CPU-only, no LLM. Every stage sits behind a small
interface, so phase 2 can plug in an LLM reranker, generation and agents
without a rewrite.

## Quick start

```bash
uv sync
uv run hs-retrieve configs/bm25.yaml     # search + score -> runs/<dataset>/bm25.trec, results.csv
uv run hs-retrieve configs/dense.yaml
uv run hs-evaluate                       # re-score every saved run, no searching
```

## Retrieve vs evaluate

Two separate jobs, joined by the run file:

```
config.yaml ──hs-retrieve──> runs/<dataset>/<name>.trec ──score vs qrels──> results.csv
                             (ranked doc ids per query)    (hs-retrieve does this
                                                            right away; hs-evaluate
                                                            redoes it from disk)
```

- **Retrieve** answers "what did the system return?": it runs the pipeline and saves, for every test query, the ranked doc ids and scores.
- **Evaluate** answers "how good was that?": it compares those lists with the qrels (human labels of which docs are relevant) and computes metrics.

Keeping them apart means a run is computed once and can be re-scored, fused
with other runs, or reranked later without searching again.

## How a query flows

```
query ─┬─> Retriever (BM25) ──┐
       └─> Retriever (dense) ─┴─> Fuser (RRF / convex) ─> Reranker (cross-encoder) ─> top 10
```

Each box is a class picked by `type:` in a YAML config. A single-retriever
config skips the fuser; no reranker means the first-stage order is kept.

## Repo map

```
hybrid_search/
  models/          interfaces and data types, one file per domain
  retrieval/       Retriever implementations (bm25.py, dense.py), embedders/, stores/
  fusion/          Fuser implementations (Wednesday: RRF, convex)
  rerank/          Reranker implementations (none.py; Thursday: cross-encoder)
  evaluation/      scoring (retrieval.py; phase 2 adds qa.py)
  data/            dataset loaders (beir.py)
  cli/             entry points, one per job (retrieve.py, evaluate.py; later agent.py, serve.py)
  pipeline.py      chains retrievers -> fuser -> reranker
  registry.py      config `type:` -> class
  run_files.py     read/write TREC run files
configs/           one YAML per experiment
```

| Path | What it does |
|---|---|
| `models/types.py` | `Doc` and `Hit` (doc id + score), the data passed between stages. |
| `models/retriever.py`, `fuser.py`, `reranker.py` | The three pipeline stage interfaces. |
| `models/embedder.py`, `vector_store.py` | The two halves of a dense retriever: which model makes vectors, and where they are stored and searched. |
| `registry.py` | Maps a config `type` to a class (`"faiss"` -> `FaissStore`). Imports lazily. A new option is one line here, or a `"module:Class"` path in the YAML. |
| `pipeline.py` | `Pipeline` runs retrievers, then the fuser, then the reranker. `build_pipeline(cfg)` builds one from a config. |
| `data/beir.py` | Downloads a BEIR dataset: corpus, test queries, qrels. |
| `retrieval/bm25.py` | Lexical search with `bm25s`: stems words, drops stopwords, scores exact term matches. |
| `retrieval/dense.py` | Embeds docs once (cached in `indexes/`), embeds each query, asks the vector store for the nearest docs. |
| `retrieval/embedders/sbert.py` | sentence-transformers embedder: bge-small by default, adds bge's query prefix, uses MPS on Apple Silicon. |
| `retrieval/stores/` | `faiss_store.py` (exact `flat` or approximate `hnsw`) and `numpy_store.py` (brute force reference). |
| `evaluation/retrieval.py` | nDCG@10, Recall@100, MRR@10 via `ranx`; upserts rows into `results.csv`. |
| `cli/retrieve.py` (`hs-retrieve`) | Config -> run file -> scores. |
| `cli/evaluate.py` (`hs-evaluate`) | Re-scores saved run files. |
| `run_files.py` | TREC run files (`qid Q0 doc rank score tag`) plus a `.json` with timings. |

Adding an option (a new fuser, reranker, vector DB): implement the interface
from `models/`, put the class next to its siblings, add one line to
`registry.py`, then pick it by `type:` in a config.

## Why run files

Every search result is saved to disk. Fusion and reranking then read cached
runs instead of searching again, which makes parameter sweeps cheap and keeps
each experiment reproducible.

## Metrics

- **nDCG@10**: are the relevant docs near the top of the first 10? Graded, rank-weighted. The headline number.
- **Recall@100**: what share of the relevant docs appear anywhere in the top 100? This caps what a reranker over the top 100 can achieve.
- **MRR@10**: how high is the first relevant doc?
