# 2. What we measure

**In short:** for every experiment we ask four questions. Is the right answer
near the very top? Is it anywhere in the first 100? How high is the first
right answer? How long did it take? Each has one number. There is no
universal "good" score: a number only means something next to a baseline on
the same data. The reference points at the end show what is typical.

## How a search is scored

For each query, the search returns documents in order, best first. We compare
that list with the labels (the human answer key, see
[01_data.md](01_data.md)), give the query a score, and average over all test
queries.

## The four numbers

| Short name | Full name | Question it answers | Range | Main use |
|---|---|---|---|---|
| **nDCG@10** | normalized Discounted Cumulative Gain at 10 | Are the right docs near the top of the first 10? | 0 to 1 | **The headline number.** Compare any two setups with this first. |
| **Recall@100** | Recall at 100 | What share of the right docs are anywhere in the top 100? | 0 to 1 | The ceiling for a reranker, which only reorders the top 100. |
| **MRR@10** | Mean Reciprocal Rank at 10 | How high is the *first* right doc? | 0 to 1 | What a user who reads one result experiences. |
| **Latency** | Time per query, in milliseconds (we record the mean and the p95, the time 95% of queries finish within) | How long one search takes | lower is better | The cost side of every trade-off. |

"@10" and "@100" mean only the top 10 or top 100 results are looked at.

### nDCG@10, with an example

The name, piece by piece: *gain* is how relevant a document is (its label
grade), *discounted* means gains lower in the list count less, *cumulative*
means we add them up over the top 10, and *normalized* means we divide by the
best possible total, so a perfect ordering scores 1. A query whose one right
document is:

| Position in results | nDCG@10 |
|---|---|
| 1st | 1.00 |
| 2nd | 0.63 |
| 3rd | 0.50 |
| 10th | 0.29 |
| below 10th | 0 |

So moving a right answer from 2nd to 1st is worth a lot; moving it from 50th
to 20th is worth nothing to this metric, but it shows up in Recall@100.

### Recall@100

If a query has 4 right documents and 3 of them appear in our top 100, recall
is 0.75. The order inside the top 100 does not matter. A later reranker can
only promote documents that are already in this list, so recall caps how much
it can help.

### MRR@10

*Reciprocal rank* is one divided by the position of the first right document:
1st gives 1.0, 2nd gives 0.5, 5th gives 0.2, outside the top 10 gives 0.
*Mean* is the average over queries.

## What counts as good, normal, or bad

**Scores depend far more on the dataset than on the system,** so industry
teams judge a number against a baseline on their own data, not against a
fixed bar. The same BM25 scores 0.665 on SciFact and 0.325 on NFCorpus. Use
these reference points instead.

**Published scores on the same benchmarks** (BEIR paper, Table 2, nDCG@10;
MS MARCO is the most used web-search benchmark):

| Benchmark | Simple baseline (BM25) | Strong system | Ours, best so far |
|---|---|---|---|
| SciFact, nDCG@10 | 0.665 (ours: 0.676) | 0.688 (BM25 + cross-encoder reranker) | 0.736 (hybrid) |
| NFCorpus, nDCG@10 | 0.325 (ours: 0.318) | 0.350 (BM25 + cross-encoder reranker) | 0.365 (hybrid) |
| MS MARCO, MRR@10 | 0.187 | about 0.39 to 0.42 (cross-encoder rerankers) | not run |

Sources: [BEIR, Thakur et al. 2021](https://arxiv.org/abs/2104.08663) (Table 2);
MS MARCO numbers from Table 2 of
[HYRR, 2022](https://arxiv.org/abs/2212.10528) (BM25 0.1874; cross-encoder
rerankers 0.390 to 0.424).

**Rules of thumb for comparing two setups on the same data.** These are
common practice in the field, not a published standard:

| Metric | Bad | Normal | Good |
|---|---|---|---|
| nDCG@10, change vs your baseline | worse than BM25 on your data | within about ±0.01 of the baseline (noise for ~300 queries) | +0.02 or more; +0.05 is a big win |
| Recall@100, before a reranker | below 0.8 when queries have 1 to 3 right answers: the reranker cannot find what is missing | 0.85 to 0.95 | above 0.95 |
| MRR@10 | below 0.3 on a single-answer task: the first right answer is usually not on the first screen | 0.5 to 0.7 | above 0.7: the right answer is usually 1st |
| Latency of retrieval, p95 | above about 250 ms | 100 to 250 ms | under 100 ms |

The latency bands are based on engineering write-ups about retrieval in chat
assistants. One caps retrieval at 250 ms p95, and 150 ms in a streaming setup
([RTInsights](https://www.rtinsights.com/real-time-rag-pipelines-achieving-sub-second-latency-in-enterprise-ai/)).
Another gives an example budget of 500 ms for the whole retrieval path, of
which 120 ms is the search itself, and stresses that the right target depends
on the product
([Supermemory](https://supermemory.ai/blog/latency-budgets-memory-retrieval/)).
These are blog figures, not standards. Our hybrid search takes about 20 ms per
query on a laptop, which is comfortably inside every budget; a reranker will
add more.

Two cautions when reading recall and MRR bands: on datasets where each query
has dozens of right answers, like NFCorpus, Recall@100 is naturally low (ours
is 0.31) because 100 slots cannot hold them all; and MRR ignores every right
answer after the first.

## How to read differences in this lab

Scores are averages over about 300 queries. A change of **0.01 (one point) or
more** in nDCG@10 is worth discussing; smaller ones can come from a handful of
queries. Always compare on the same dataset.

## Metrics for later phases

When the agent arrives (Thursday), it is scored on its final *answer*, not on
a list of documents:

- **EM (Exact Match):** is the answer exactly the reference answer (after
  lowercasing and removing punctuation)?
- **F1 (token-level F1 score):** how many words the answer shares with the
  reference, giving partial credit.

## Where this lives

`lab/search/evaluate.py` computes the search metrics with the `ranx` library.
Every `lab search` run adds one row per dataset to `results/scores.csv`.
