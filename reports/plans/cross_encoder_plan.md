# Plan: cross-encoder reranker

**Status:** approved Nov 4, with C1 and C2 only. Work in a new worktree on branch `cross-encoder-reranker`. This replaces the experiment choices in `reranking_plan.md`, which remains as background.

We add a cross-encoder that re-reads the top results of each search and reorders them, then measure whether the better order is worth the extra time.

## Setup in the new worktree

Git ignores `results/retrieved/`, `cache/` and `.venv`, so a new worktree lacks them. Before anything else:

```bash
uv sync
cp -R <main folder>/results/retrieved results/retrieved
cp -R <main folder>/cache cache
```

The main folder is `/Users/tuannguyen/Eduspace/uoft_myself`. Copying saves re-encoding the documents and re-running the first-stage searches.

Commit after each step, and don't push. Stage files by name, not with `git add .`.

## How it works

A first-stage search looks at the query and each document separately, so it is fast but rough. A cross-encoder reads them together, as one piece of text, and outputs one relevance number. It is more accurate, but it must run the model once per (query, document) pair, so it only sees a shortlist.

1. The first stage (BM25, dense or hybrid) returns its ranked list.
2. The cross-encoder scores the top N documents, where N is the **depth**.
3. Those N are sorted by the new score. Everything below N keeps its old order.

Because it only reorders, it can never add a missed document. So Recall@100 stays the same as the first stage at all our depths, and we judge it on **nDCG@10, MRR@10 and time**.

**What to expect:** SciFact has room to gain, since 96.5% of right papers are already in the top 100 while nDCG@10 is 0.736. NFCorpus has less, with Recall@100 at 0.315. MiniLM was trained on web search, not science or medicine, so it could even lose points on top of our hybrid. We would report that as a real result.

## What we build

Paths are under `lab/`.

| File | Change | Why |
|---|---|---|
| `search/rerankers/interface.py` | Add an optional `index(corpus)` step, a no-op by default | Today a reranker gets ids and scores only, and a cross-encoder needs the text. The agent will reuse this lookup |
| `search/rerankers/cross_encoder.py` | New `CrossEncoderReranker(model, depth, batch_size, max_length)` | The reranker itself, using the `sentence-transformers` package we already have |
| `search/rerankers/none.py` | Fix the docstring, which says "lands Thursday" | Now out of date |
| `search/registry.py` | One new line, `cross_encoder` | Lets a config pick it by `type:` |
| `search/experiment.py` | Also index the reranker | So `lab search` works with a reranker end to end |
| `search/rerank_offline.py` | New: score saved results once, then build each depth | Keeps experiments cheap (see below) |
| `cli.py` | New `lab rerank <config>` command | Same pattern as `lab fuse` |
| `search/plots.py` | New nDCG@10 vs time plot | Answers "is it worth the wait?" |

Any Hugging Face cross-encoder then becomes a one-line config change:

```yaml
reranker: {type: cross_encoder, model: cross-encoder/ms-marco-MiniLM-L-6-v2, depth: 50}
```

**Score once, use three times.** Each pair is scored on its own, so the scores for the top 100 already contain those for the top 20 and top 50. `lab rerank` reads a saved first-stage result, scores its top 100 once, caches those scores in `cache/`, and builds all three depths from them. This saves about 40% compared with running each depth separately (100 pairs per query instead of 170).

**Timing is measured separately,** since scoring once hides the real cost of each depth. We run each depth live on about 50 queries per dataset, one at a time. That gives ms per query (mean and p95). We also time one setting on CPU, so the CPU-only claim stays honest. Models otherwise run on the M1's GPU (MPS).

## Experiments

Both runs cover SciFact and NFCorpus, reusing the first-stage results we already saved, so no search is repeated.

| Run | Model | Re-ranks | Depth | Pairs to score | Rough time on the M1 |
|---|---|---|---|---|---|
| C1 | `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters, fast) | BM25, dense, hybrid RRF, hybrid convex | 20, 50, 100 | about 249k | 10 to 25 min |
| C2 | `BAAI/bge-reranker-v2-m3` (0.6B parameters, about 2.4 GB, open weights) | Hybrid convex | Best depth from C1 | up to 62k | 20 to 90 min |

Times are guesses until the first 50 queries run. Stop and tell Tuan if they are far off. C2 starts only after C1 works. C1 also shows whether the choice of fusion method still matters after reranking.

**Outputs:**

- A row per setting in `results/scores.csv`, named like `hybrid_convex+minilm_d50`
- The nDCG@10 vs time plot in `results/plots/`
- `reports/05_reranking.md`, in the same plain style as the fusion report, with 5 to 10 examples of queries it fixed or broke

**Left out:** score mixing and paid APIs, including Cohere. Both can be added later without rework.

## Checks and done criteria

**Tests** (`tests/test_rerank.py`), each catching a mistake that would still produce believable numbers:

| Check | Catches |
|---|---|
| Output holds exactly the same documents as the input | Dropped or duplicated documents |
| Depth N changes only the first N positions | Reordering the tail by accident |
| Depth 0 equals the first-stage result | Wrong baseline comparison |
| A fake model with known scores gives the expected order | Sorting the wrong way |
| Live `lab search` and offline `lab rerank` give the same nDCG@10 | The two paths drifting apart |

**Done means:**

- [ ] All tests pass, including the fusion tests
- [ ] C1 and C2 rows are in `results/scores.csv`
- [ ] We can say at which depth the gain stops being worth the time
- [ ] The plot and report are written
- [ ] The [project outline](https://claude.ai/artifact/BrRQhrXVnrFevmsosgSbKU) matches what we did

The goal we check against is at least 1 nDCG@10 point over the hybrid on SciFact. Missing it is still a valid finding, not a failed project.
