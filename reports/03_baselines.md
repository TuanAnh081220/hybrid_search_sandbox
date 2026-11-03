# 3. Starting point: BM25 and dense search

**In short:** we built the two standard ways to search and measured them on
both datasets. Dense search (matching by meaning) beats BM25 (matching words)
on average, by 3.7 points on SciFact and 2.5 on NFCorpus. But each one wins on
a different set of queries, which is the reason to combine them
([04_fusion.md](04_fusion.md)).

## The two retrievers

| | BM25 | Dense |
|---|---|---|
| Idea | Score documents by shared words; rare words count more | Turn text into a vector of numbers that captures meaning; find the closest vectors |
| Strong at | Exact names and terms ("kohlrabi", gene names) | Paraphrase ("silencing Bcl2" vs "BCL-2 is required") |
| Weak at | Different words for the same thing | Rare terms it never learned well |
| Our setup | `bm25s` library, standard settings (k1 = 0.9, b = 0.4), English stemming so "infections" matches "infected" | `bge-small-en-v1.5` model (33M parameters), FAISS exact search |
| Training needed | None | None (we use a ready-made model) |

Both search the whole collection for every query and keep the top 1,000.

## Results

| Dataset | Retriever | nDCG@10 | Recall@100 | MRR@10 | ms per query |
|---|---|---|---|---|---|
| SciFact | BM25 | 0.676 | 0.913 | 0.641 | 1 |
| SciFact | Dense | **0.713** | **0.942** | **0.682** | 20 |
| NFCorpus | BM25 | 0.318 | 0.246 | 0.521 | 1 |
| NFCorpus | Dense | **0.343** | **0.311** | **0.527** | 17 |

These match published numbers for the same methods (within about 0.01), so
the setup is sound. Metrics are explained in [02_metrics.md](02_metrics.md).

Two things stand out:

- **Dense costs about 20 times more time** (20 ms vs 1 ms per query). Nearly
  all of it is running the model on the query; the vector search itself takes
  under a millisecond at this size.
- **On SciFact, the right paper is usually found, just not at the top.**
  Recall@100 is 0.94 but nDCG@10 is 0.71. That gap is what a reranker can close.
  On NFCorpus, recall is the bottleneck (0.31): most right documents are not in
  the top 100 at all.

## Each one wins different queries

Comparing per query (a difference of more than 0.01 in nDCG@10):

| | Dense better | BM25 better | About equal | Both fail (0) |
|---|---|---|---|---|
| SciFact (300) | 74 | 47 | 179 | 34 |
| NFCorpus (323) | 118 | 82 | 123 | 79 |

Dense wins more often, but BM25 still wins a large share: 47 and 82 queries.

Typical cases (position of the first right document):

| Query | BM25 | Dense | Why |
|---|---|---|---|
| "Silencing of Bcl2 is important for the maintenance and progression of tumors." (SciFact) | 72nd | **1st** | Right paper says "BCL-2 is required for maintenance": same meaning, different words |
| "myelopathy" (NFCorpus) | not found | **1st** | No document contains the word, so BM25 has nothing to match |
| "kohlrabi" (NFCorpus) | **1st** | 19th | A rare word that appears in the right document's title |
| "Ivermectin is used to treat onchocerciasis." (SciFact) | **1st** | 59th | Two rare drug and disease names, a strength of word matching |

## Takeaway

Neither retriever is enough on its own. Dense is better on average, BM25 is
better on rare exact terms, and they make different mistakes. That is exactly
the situation where combining them should help.

How to reproduce:

```bash
uv run lab search configs/search/bm25.yaml
uv run lab search configs/search/dense.yaml
```
