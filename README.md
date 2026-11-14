# Search, agents and inference lab

A learning sandbox with one module per goal:

1. **Hybrid search** (phase 1, `lab/search`): BM25 + dense retrieval, fusion,
   and cross-encoder reranking on BEIR SciFact and NFCorpus. Runs on CPU or the M1 GPU, no LLM.
2. **Agents** (phase 2, `lab/agents`): ReAct / IRCoT agents that call search as a tool,
   using an LLM through an API (DeepSeek) at first.
3. **Inference** (phase 3, `lab/inference`): running the LLM ourselves, local Qwen via
   Ollama then vLLM serving, with latency benchmarks. The LLM client itself lives in
   `lab/llm` and does not change: our own server is a new `base_url` in `configs/llm/`.

## Quick start

```bash
uv sync
uv run lab --help                                # every command
uv run lab search configs/search/bm25.yaml       # search + score
uv run lab search configs/search/dense.yaml
uv run lab score                                 # re-score saved rankings, no searching
uv run lab fuse configs/search/tuning/fusion.yaml  # try every fusion setting on saved results
uv run lab plot fusion                           # -> results/plots/fusion_alpha_<dataset>.png
uv run lab rerank configs/search/tuning/rerank_minilm.yaml  # rerank saved results at each depth
uv run lab plot rerank                           # -> results/plots/rerank_time_<dataset>.png
uv run pytest                                    # fusion and reranker checks, incl. against ranx
```

## Phase 2: agents on HotpotQA

Needs `DEEPSEEK_API_KEY` in the environment (shell profile, or `.env`, which git ignores).

```bash
uv run lab search configs/search/hotpot_hybrid.yaml           # E0: does one search find both gold paragraphs? (no LLM)
uv run --env-file .env lab agent configs/agents/closed_book.yaml --limit 10   # trial: 10 questions
uv run --env-file .env lab agent configs/agents/react_hybrid.yaml --workers 6  # E4, all 300
uv run lab agent configs/agents/react_hybrid.yaml --rescore    # traces -> scores, no LLM calls
uv run python -m lab.agents.compare ircot_hybrid react_hybrid  # F1 difference with a bootstrap range
```

The pooled corpus (same 300 questions, 66,581 paragraphs) uses the `*_pooled.yaml` configs; on macOS the lab sets `OMP_NUM_THREADS=1` itself (PyTorch and FAISS clash otherwise); a value set in the shell still wins. Write-up: reports/07_pooled.md.

Answer scores go to `results/agents/scores.csv` (`--limit` trials to `trials.csv`), every step of every question to
`results/agents/traces/<run>.jsonl`. LLM replies are cached in `cache/llm/`, so a
rerun is free. Plan: `reports/plans/agents_implementation_plan.md`.

## Search then score

Two jobs, joined by a saved file:

```
configs/search/x.yaml ──lab search──> results/retrieved/<dataset>/x.trec ──score vs labels──> results/scores.csv
                                      (top docs per query, in order)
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
  common/        Doc, Hit, datasets/ (BEIR, HotpotQA), the generic Registry
  search/        phase 1
    retrievers/    interface.py, bm25.py, dense.py
      embedders/     interface.py, sbert.py
      vector_stores/ interface.py, faiss_store.py, numpy_store.py
    fusion/        interface.py, rrf.py, convex.py, normalize.py, offline.py (tuning)
    rerankers/     interface.py, none.py, cross_encoder.py
    registry.py    config `type:` -> class, for every search component
    searcher.py    retrievers -> fusion -> reranker
    experiment.py  config -> rankings -> scores
    rerank_offline.py  score saved results once, build each depth, time each depth
    evaluate.py    nDCG@10, Recall@100, MRR@10 -> scores.csv
    rankings.py    save/load rankings (TREC format)
    plots.py       plots from tuning results and scores
  agents/        phase 2: baselines, ReAct, IRCoT, search tool, answer scoring, `lab agent`
  llm/           phase 2: the LLM client with a disk cache (DeepSeek now, our own server later)
  inference/     phase 3: serving configs and benchmarks
  cli.py         the `lab` command
configs/search/  one YAML per search experiment; tuning/ for `lab fuse` and `lab rerank`
configs/agents/  one YAML per agent run (block E)
configs/llm/     which LLM, its address and prices
reports/         plain-language write-ups: data, metrics, baselines, fusion, reranking, agents
                 plans/ for plans, reviews/ for reviews of finished work
results/
  scores.csv     headline numbers, one row per dataset x experiment
  retrieved/     top docs each experiment returned per query (gitignored, rebuilt)
  tuning/        every setting tried while tuning a knob (e.g. fusion.csv)
  plots/         figures used by the reports
  agents/        scores.csv (answer scores), trials.csv (--limit runs) and traces/<run>.jsonl (every step of every question)
cache/           doc embeddings, reranker scores and LLM replies (gitignored, rebuilt)
```

Dependencies point one way: `agents` uses `search` and `llm`; `search` never
imports either.

**Adding an option** (a fusion method, reranker, vector DB): implement the
`interface.py` in its folder, put the class beside its siblings, add one line
to `lab/search/registry.py`, then pick it by `type:` in a config.

## Reports

Start here if you want the story rather than the code:

1. [The data](reports/01_data.md)
2. [What we measure](reports/02_metrics.md)
3. [Starting point: BM25 and dense](reports/03_baselines.md)
4. [Combining them: fusion](reports/04_fusion.md)
5. [Rereading the top results: reranking](reports/05_reranking.md)
6. [An LLM that searches: ReAct and IRCoT on HotpotQA](reports/06_agents.md)
7. [A harder haystack: ReAct and IRCoT on 66k paragraphs](reports/07_pooled.md)

Reviews of the reranking and agent work: [reranking](reports/reviews/reranker_review.md), [agents](reports/reviews/agents_review.md).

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

Reranking did not clearly beat the hybrid, so hybrid convex alone stays the default. The best result was `bge-reranker-v2-m3` at depth 20 on SciFact: nDCG@10 0.744, within noise of the hybrid, at about 2.7 s per query. Full write-up in `reports/05_reranking.md`.

Agents (300 HotpotQA questions, `deepseek-flash`): ReAct reached F1 0.759 and IRCoT 0.778, level within the noise, against 0.717 for one search (bridge questions: 0.767, 0.782, 0.704); given the gold paragraphs the LLM reaches 0.810, and from memory alone 0.555. BM25 costs one search 5.9 F1 points but costs an agent almost nothing. Full write-up in `reports/06_agents.md`.

Fusion findings (`results/tuning/fusion.csv`, `results/plots/`; full write-up in `reports/04_fusion.md`):

1. Hybrid beats both single retrievers on both datasets: +2.3 nDCG@10 points over dense on SciFact, +2.2 on NFCorpus. Fusion adds no measurable latency (hybrid ≈ BM25 + dense, within timing noise); the time is dense query encoding.
2. Tuned convex beats RRF (k 60) by 1.7 points on SciFact and 0.3 on NFCorpus. The α curve is a hump peaking at 0.5 to 0.7, right of centre because dense is the stronger retriever.
3. α transfers. SciFact's best (0.5, min-max) scores 0.3646 on NFCorpus against that dataset's own best 0.3660 (α 0.6); NFCorpus's best scores 0.7298 on SciFact. Both still beat RRF, so the reported convex numbers are not just tuned on the test set. Min-max and z-score are within 0.5 points at their best α.
4. RRF barely cares about k: 0.719 to 0.727 on SciFact, 0.360 to 0.366 on NFCorpus across k = 1 to 100.

![nDCG@10 vs alpha, SciFact](results/plots/fusion_alpha_scifact.png)

## Metrics

- **nDCG@10**: are the relevant docs near the top of the first 10? Graded, rank-weighted. The headline number.
- **Recall@100**: what share of the relevant docs appear anywhere in the top 100? This caps what a reranker over the top 100 can achieve.
- **MRR@10**: how high is the first relevant doc?

## Glossary (terms you'll meet in papers)

| Here | In IR papers |
|---|---|
| retrieved results, rankings | run, run file |
| labels | qrels |
| `num_candidates` | first-stage depth |
| `Searcher` | retrieval pipeline |
