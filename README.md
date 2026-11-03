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
uv run lab fuse configs/search/sweeps/fusion.yaml  # fusion sweep over saved rankings
uv run lab plot fusion                           # -> plots/fusion_alpha_<dataset>.png
uv run pytest                                    # fusion checks, incl. against ranx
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
    fusion/        interface.py, rrf.py, convex.py, normalize.py, offline.py (sweeps)
    rerankers/     interface.py, none.py (cross-encoder lands Wednesday)
    registry.py    config `type:` -> class, for every search component
    searcher.py    retrievers -> fusion -> reranker
    experiment.py  config -> rankings -> scores
    evaluate.py    nDCG@10, Recall@100, MRR@10 -> scores.csv
    rankings.py    save/load rankings (TREC format)
    plots.py       plots from sweep results
  agents/        phase 2
  inference/     phase 2
  cli.py         the `lab` command
configs/search/  one YAML per search experiment (agents/, inference/ later)
configs/search/sweeps/  grids for `lab fuse`
scores.csv       one row per dataset x config, committed
sweeps/, plots/  sweep tables and plots, committed
rankings/, cache/  saved rankings and doc embeddings (gitignored, rebuilt by `lab search`)
```

Dependencies point one way: `agents` uses `search` and `inference`; `search`
never imports either.

**Adding an option** (a fusion method, reranker, vector DB): implement the
`interface.py` in its folder, put the class beside its siblings, add one line
to `lab/search/registry.py`, then pick it by `type:` in a config.

## Results so far

| Dataset | Config | nDCG@10 | Recall@100 | MRR@10 | ms/query |
|---|---|---|---|---|---|
| SciFact | hybrid_convex (α 0.5, min-max) | **0.736** | 0.965 | 0.701 | 20 |
| SciFact | hybrid_rrf (k 60) | 0.719 | 0.965 | 0.683 | 19 |
| SciFact | dense | 0.713 | 0.942 | 0.682 | 20 |
| SciFact | bm25 | 0.676 | 0.913 | 0.641 | 1 |
| NFCorpus | hybrid_convex (α 0.5, min-max) | **0.365** | 0.315 | 0.577 | 18 |
| NFCorpus | hybrid_rrf (k 60) | 0.361 | 0.315 | 0.569 | 16 |
| NFCorpus | dense | 0.343 | 0.311 | 0.527 | 17 |
| NFCorpus | bm25 | 0.318 | 0.246 | 0.521 | 1 |

Fusion findings (`sweeps/fusion.csv`, `plots/`):

1. Hybrid beats both single retrievers on both datasets: +2.3 nDCG@10 points over dense on SciFact, +2.2 on NFCorpus. Fusion adds no measurable latency (hybrid ≈ BM25 + dense, within timing noise); the time is dense query encoding.
2. Tuned convex beats RRF (k 60) by 1.7 points on SciFact and 0.3 on NFCorpus. The α curve is a hump peaking at 0.5 to 0.7, right of centre because dense is the stronger retriever.
3. α transfers. SciFact's best (0.5, min-max) scores 0.3646 on NFCorpus against that dataset's own best 0.3660 (α 0.6); NFCorpus's best scores 0.7298 on SciFact. Both still beat RRF, so the reported convex numbers are not just tuned on the test set. Min-max and z-score are within 0.5 points at their best α.
4. RRF barely cares about k: 0.719 to 0.727 on SciFact, 0.360 to 0.366 on NFCorpus across k = 1 to 100.

![alpha sweep, SciFact](plots/fusion_alpha_scifact.png)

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
