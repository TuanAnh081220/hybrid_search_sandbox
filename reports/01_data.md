# 1. The data

**In short:** we test on two small public datasets from the BEIR benchmark.
SciFact has long, precise questions with one right answer each. NFCorpus has
very short, casual questions with dozens of right answers each. They stress
search in opposite ways, which is why we use both.

## What a dataset contains

Each dataset has three parts:

| Part | What it is | Example (SciFact) |
|---|---|---|
| Documents | The collection we search: titles + abstracts of papers | "Antiapoptotic BCL-2 is required for maintenance of a model leukemia." + abstract |
| Queries | The questions we search with | "Silencing of Bcl2 is important for the maintenance and progression of tumors." |
| Labels | Which documents a human judged relevant to each query | query 1088 → that BCL-2 paper |

The labels are the answer key. Every score in this lab compares what our
search returned with these labels. We only use the official test queries.

## The two datasets side by side

| | SciFact | NFCorpus |
|---|---|---|
| Topic | Scientific claims (biomedical) | Nutrition and health |
| Documents | 5,183 abstracts | 3,633 abstracts |
| Document length (median) | 213 words | 250 words |
| Test queries | 300 | 323 |
| Query length (median) | 12 words | **2 words** |
| Relevant docs per query (median) | **1** (92% of queries have exactly 1) | **16** (mean 38, up to 475) |
| Label grades | relevant / not | very relevant (2), relevant (1) |
| Query words found in the relevant doc | 50% | **20%** |

The last row is the share of a query's words (4+ letters) that also appear in
its relevant documents. It is a rough measure of how much word matching can
help.

## What this means for search

**SciFact is a needle in a haystack.** Queries are full sentences with exact
technical terms ("ureABIEFGH gene cluster", "PRR MDA5"), and there is usually
one right paper. Matching rare exact words works well here, and missing the one
right paper costs the whole query.

**NFCorpus is vague and broad.** Queries look like web searches or article
titles ("myelopathy", "betel nuts", "Starving Tumors of Their Blood Supply").
They are written in everyday language, while the documents are technical
papers, so only 20% of query words appear in the right documents. Matching by
meaning matters more here, and with dozens of right answers, scores are lower
across the board (about 0.35 vs 0.7 on SciFact). That gap reflects the
dataset, not a broken system.

## Where the data comes from

Both are loaded from the Hugging Face hub (`BeIR/scifact`, `BeIR/nfcorpus`,
and their `-qrels` label sets) by `lab/common/datasets/beir.py`. BEIR is a
standard benchmark ([Thakur et al., 2021](https://arxiv.org/abs/2104.08663)),
so our numbers can be compared with published ones.
