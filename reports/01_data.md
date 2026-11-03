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

## A peek at the raw records

Each part is a table of records. Here is one of each, exactly as loaded from
Hugging Face (long text cut with "..."). The ids are what link them.

**SciFact**

```json
// documents ("corpus"): 5,183 records
{"_id": "37549932",
 "title": "Antiapoptotic BCL-2 is required for maintenance of a model leukemia.",
 "text": "Resistance to apoptosis, often achieved by the overexpression of antiapoptotic proteins, is common and perhaps required in the genesis of cancer. However, it remains uncertain whether apoptotic defects are essential for tumor maintenance. ..."}

// queries: the query has no title, only text
{"_id": "1088", "title": "",
 "text": "Silencing of Bcl2 is important for the maintenance and progression of tumors."}

// labels ("qrels"): query 1088 -> document 37549932 is relevant (score 1)
{"query-id": 1088, "corpus-id": 37549932, "score": 1}
```

**NFCorpus**: same three formats, but ids are text and labels are graded.

```json
// a query with 8 labeled documents
{"_id": "PLAIN-430", "title": "",
 "text": "Are krill oil supplements better than fish oil capsules?"}

// labels: score 2 = very relevant, 1 = relevant
{"query-id": "PLAIN-430", "corpus-id": "MED-927", "score": 2}
// MED-927: "Evaluation of the effects of Neptune Krill Oil on the clinical course of hyperlipidemia."
{"query-id": "PLAIN-430", "corpus-id": "MED-928", "score": 2}
// MED-928: "Incorporation of EPA and DHA into plasma phospholipids in response to different omega-3 fa..."
```

Any document without a label for a query counts as not relevant. When we
search, we combine `title` and `text` into one string per document.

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
