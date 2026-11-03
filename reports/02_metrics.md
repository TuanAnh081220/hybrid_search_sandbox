# 2. What we measure

**In short:** for every experiment we ask four questions. Is the right answer
near the very top? Is it anywhere in the first 100? How high is the first
right answer? How long did it take? Each has one number.

## How a search is scored

For each query, the search returns documents in order, best first. We compare
that list with the labels (the human answer key, see
[01_data.md](01_data.md)), give the query a score, and average over all test
queries.

## The four numbers

| Metric | Question it answers | Range | Main use |
|---|---|---|---|
| **nDCG@10** | Are the right docs near the top of the first 10? | 0 to 1 | **The headline number.** Compare any two setups with this first. |
| **Recall@100** | What share of the right docs are anywhere in the top 100? | 0 to 1 | The ceiling for a reranker, which only reorders the top 100. |
| **MRR@10** | How high is the *first* right doc? | 0 to 1 | What a user who reads one result experiences. |
| **Latency** | Milliseconds to answer one query | lower is better | The cost side of every trade-off. |

### nDCG@10, with an example

nDCG rewards right documents more the higher they appear, and it can use
grades (very relevant counts more than relevant). A query whose one right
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

One divided by the position of the first right document: 1st gives 1.0, 2nd
gives 0.5, 5th gives 0.2, outside the top 10 gives 0.

## How to read differences

Scores are averages over about 300 queries. As a rule of thumb, a change of
**0.01 (one point) or more** in nDCG@10 is worth discussing; smaller ones can
come from a handful of queries. Always compare on the same dataset: SciFact
scores sit near 0.7 and NFCorpus near 0.35 because the datasets differ, not
the systems.

## Metrics for later phases

When the agent arrives (Thursday), it is scored on its final *answer*, not on
a list of documents:

- **Exact match:** is the answer exactly the reference answer (after
  lowercasing and removing punctuation)?
- **F1:** how many words the answer shares with the reference, giving partial
  credit.

## Where this lives

`lab/search/evaluate.py` computes the search metrics with the `ranx` library.
Every `lab search` run adds one row per dataset to `results/scores.csv`.
