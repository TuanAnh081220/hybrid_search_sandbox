# Search, agents and inference lab

A learning sandbox with one module per goal:

1. **Hybrid search** (phase 1, `lab/search`): BM25 + dense retrieval, fusion,
   and cross-encoder reranking on BEIR SciFact and NFCorpus. CPU-only, no LLM.
2. **Agents** (phase 2, `lab/agents`): ReAct / IRCoT agents that call search as a tool.
3. **Inference** (phase 2, `lab/inference`): serving and benchmarking an LLM on vLLM.

## Quick start

```bash
uv sync
uv run lab --help                                # every command
uv run lab search configs/search/bm25.yaml       # search + score
uv run lab search configs/search/dense.yaml
uv run lab score                                 # re-score saved rankings, no searching
```

## Search then score

Two jobs, joined by a saved file:

```
configs/search/x.yaml ──lab search──> rankings/<dataset>/x.trec ──score vs labels──> scores.csv
                                      (ranked doc ids per query)
```

- **Search** answers "what did the system return?": it saves, for every test query, the ranked doc ids and scores.
- **Score** answers "how good was that?": it compares those rankings with the labels (human judgments of which docs are relevant).

`lab search` does both. `lab score` re-scores saved rankings, e.g. after
adding a metric. Rankings are saved so fusion and reranking can reuse them.

## How a query flows

```
query ─┬─> retriever (BM25) ──┐
       └─> retriever (dense) ─┴─> fusion (RRF / convex) ─> reranker (cross-encoder) ─> top 10
```

`Searcher` (lab/search/searcher.py) runs this flow. Each box is a class picked
by `type:` in the YAML config; one retriever skips fusion, no reranker keeps
the first-stage order.

## Configs

One YAML file = one experiment: which components, with which settings.

```yaml
name: dense                  # names the rankings file and the scores.csv row
datasets: [scifact, nfcorpus]
top_k: 1000                  # how many ranked docs to save per query
retrievers:
  - type: dense
    embedder: {type: sentence-transformers, model: BAAI/bge-small-en-v1.5}
    store: {type: faiss, index: flat}      # swap the vector DB here
```

## Layout

```
lab/
  common/        Doc, Hit, datasets/ (BEIR), the generic Registry
  search/        phase 1
    retrievers/    interface.py, bm25.py, dense.py
      embedders/     interface.py, sbert.py
      vector_stores/ interface.py, faiss_store.py, numpy_store.py
    fusion/        interface.py (RRF, convex land Wednesday)
    rerankers/     interface.py, none.py (cross-encoder lands Thursday)
    registry.py    config `type:` -> class, for every search component
    searcher.py    retrievers -> fusion -> reranker
    experiment.py  config -> rankings -> scores
    evaluate.py    nDCG@10, Recall@100, MRR@10 -> scores.csv
    rankings.py    save/load rankings (TREC format)
  agents/        phase 2
  inference/     phase 2
  cli.py         the `lab` command
configs/search/  one YAML per search experiment (agents/, inference/ later)
scores.csv       one row per dataset x config, committed
rankings/, cache/  saved rankings and doc embeddings (gitignored, rebuilt by `lab search`)
```

Dependencies point one way: `agents` uses `search` and `inference`; `search`
never imports either.

**Adding an option** (a fusion method, reranker, vector DB): implement the
`interface.py` in its folder, put the class beside its siblings, add one line
to `lab/search/registry.py`, then pick it by `type:` in a config.

## Metrics

- **nDCG@10**: are the relevant docs near the top of the first 10? Graded, rank-weighted. The headline number.
- **Recall@100**: what share of the relevant docs appear anywhere in the top 100? This caps what a reranker over the top 100 can achieve.
- **MRR@10**: how high is the first relevant doc?

## Glossary (terms you'll meet in papers)

| Here | In IR papers |
|---|---|
| rankings | run, run file |
| labels | qrels |
| `num_candidates` | first-stage depth |
| `Searcher` | retrieval pipeline |
