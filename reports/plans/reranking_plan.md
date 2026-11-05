# Plan: reranking (cross-encoder and alternatives)

**In short:** add a second stage that rereads the top results of the hybrid search with a slower, smarter model and reorders them. Start with two ready-made cross-encoders (MiniLM, fast; bge-reranker-base, stronger), score the top 100 once per query, and measure depth 20 / 50 / 100 from that. Biggest risk: a reranker trained on web search can make our already good hybrid *worse* on science and medical text on science and medical text; we will measure that honestly. No code yet; questions for you are at the end.

## 1. Where we are

| Dataset | Best so far (hybrid, convex α 0.5) | Recall@100 | What it means |
|---|---|---|---|
| SciFact | nDCG@10 **0.736** | 0.965 | The right paper is almost always in the top 100, just not always in the top 10. A reranker can fix that. |
| NFCorpus | nDCG@10 **0.365** | 0.315 | Most right documents are not in the top 100 at all. A reranker can only reorder what it is given, so expect a small gain here. |

The pipeline already has a reranker slot (`Reranker` interface, `NoRerank` placeholder). One gap: the slot receives only document ids and scores, not the text, and a cross-encoder needs the text.

## 2. The idea in plain words

The first stage (BM25 + dense) is fast because it looks at the query and each document **separately**: documents are turned into vectors or word counts ahead of time, and the query is matched against them. That is why it can search thousands of documents in 20 ms.

A **cross-encoder** reads the query and one document **together**, as one piece of text, and outputs one number: "how well does this document answer this query?". Reading them together lets it notice things like "the claim says X *increases* Y, this abstract says X *decreases* Y". The price: nothing can be precomputed, so it must run the model once per (query, document) pair. That is too slow for the whole collection, but fine for the top 20 to 100.

So: **first stage finds candidates cheaply, reranker sorts the shortlist carefully.** The "depth" is how many candidates the reranker reads. Deeper = more chances to rescue a buried right answer, but more time.

## 3. Short literature review: the options

| Option | How it works, simply | Strength | Cost on our M1 | Fit for this project |
|---|---|---|---|---|
| **Cross-encoder (BERT-style)**, e.g. MiniLM-L6, [Nogueira & Cho 2019](https://arxiv.org/abs/1901.04085) | Reads query + doc together, outputs a relevance score | The standard; big gains on web search | MiniLM: small (22M parameters), roughly 0.2 to 0.5 s per query at depth 100 | **Yes, main baseline** |
| **BGE rerankers** (bge-reranker-base / large / v2-m3, BAAI) | Same cross-encoder idea, newer and trained on more varied data, including some science and medical | Usually beats MiniLM on BEIR-style data | base (280M): roughly 5 to 10 times slower than MiniLM; v2-m3 (568M): slower again | **Yes, the "stronger" model** |
| **monoT5**, [Nogueira et al. 2020](https://arxiv.org/abs/2003.06713) | A T5 model asked "is this document relevant? true / false"; the probability of "true" is the score | Strong zero-shot results on BEIR (a good reference point in papers) | 220M (base) to 3B; base is similar to bge-base in speed | Optional extra; same slot, nothing new to learn |
| **ColBERT late interaction**, [Khattab & Zaharia 2020](https://arxiv.org/abs/2004.12832), [ColBERTv2](https://arxiv.org/abs/2112.01488) | Keeps one small vector **per word** of each document, precomputed; scores by matching each query word to its best document word | Much faster than a cross-encoder, close in quality; can be a first stage too | Cheap at query time, but storing per-word vectors and a new index is real work | Not now. It is really a better *retriever*, a different project |
| **LLM listwise rerankers**: [RankGPT](https://arxiv.org/abs/2304.09542), RankZephyr | Give an LLM the query and 20 short documents, ask it to output them in order; slide a window over the top 100 | Best quality in recent papers | Seconds to tens of seconds per query; needs a large LLM or a paid API | **Phase 2**, already in the outline; the cross-encoder results become its baseline |
| **Hosted APIs**: Cohere Rerank, Jina, Voyage | A cross-encoder run by a company; you send query + docs, get scores back | Strong, no setup | Paid per call, network latency, data leaves your machine | Optional comparison only, if you want it |

What the papers tell us that matters here:

1. **Rerankers help most when the first stage is weak.** In the BEIR paper, BM25 + MiniLM cross-encoder reached about 0.688 on SciFact and 0.350 on NFCorpus (from memory, check before quoting). Our hybrid **without** a reranker is already at 0.736 and 0.365. So MiniLM on top of hybrid may gain little, or even lose a point.
2. **Training data matters more than size.** MiniLM was trained only on web search questions (MS MARCO). Scientific claims and medical jargon are a different world. Newer rerankers (BGE) trained on more varied data usually transfer better.
3. **Mixing scores is a known safety net.** Instead of trusting the reranker alone, final score = w · reranker + (1 − w) · first stage (both rescaled to 0 to 1). It is the same convex trick as our fusion, and it often recovers cases where the reranker is overconfident.

**Recommendation:** keep the outline's choice (MiniLM + bge-reranker-base) and report the reranker alone. Score mixing (point 3) can come later; the saved pair scores make it a quick add. Leave ColBERT out, and leave LLM reranking for phase 2 as planned.

## 4. What we will build (Wednesday)

1. **Give the reranker the text.** Add an `index(corpus)` step to `Reranker`, like retrievers already have, so it keeps an id-to-text lookup. `NoRerank` ignores it. The agent will need the same lookup on Thursday.
2. **`CrossEncoderReranker`** in `lab/search/rerankers/cross_encoder.py`, using `sentence-transformers`' `CrossEncoder` (already installed). Settings: model name, depth, batch size, max length (512 tokens; SciFact abstracts mostly fit). One line in `registry.py`.
3. **What comes out:** the top N, reordered, followed by the rest in their original order. This keeps Recall@100 meaningful and makes "depth 20" a fair comparison with "depth 100".
4. **Score once, slice three times.** A cross-encoder scores each pair on its own, so scores for the top 100 already contain the scores for the top 20 and top 50. A new `lab rerank` command (like `lab fuse`) reads saved rankings, scores the top 100 once, saves the pair scores, and builds depth 20 / 50 / 100 results from them. This cuts compute by about half.
5. **Timing done honestly.** Because of the trick above, time is measured separately: run each depth live on a sample of about 50 queries per dataset and report ms per query, mean and 95th percentile, the same way `experiment.py` times search today.
6. **Easy to extend:** the model is just a name in the YAML config, so any Hugging Face cross-encoder (bge-reranker-v2-m3, mxbai, jina) is a config edit. monoT5, an API reranker (Cohere) or an LLM reranker later becomes one new class beside `cross_encoder.py`, behind the same `Reranker` interface, plus one registry line.
7. **Tests:** depth 0 equals the first-stage ranking exactly; the output always has the same documents as the input; depth N only changes the first N positions.

## 5. Experiments (Block C)

| Run | Models | First stages | Depths | Datasets |
|---|---|---|---|---|
| C1 main sweep | MiniLM-L6 | BM25, dense, hybrid RRF, hybrid convex | 20, 50, 100 | SciFact, NFCorpus |
| C2 stronger model | bge-reranker-base | hybrid convex (others if time) | best depth from C1 | both |

Each row reports nDCG@10, Recall@100, MRR@10 and ms per query, into `results/scores.csv`.

**Plots:** nDCG@10 against ms per query (one point per model × depth; the "is it worth the wait?" plot from the outline).

**Rough time budget on the M1:** MiniLM, 3 first stages × 2 datasets × 623 queries × 100 docs ≈ 370k pairs, about 20 to 40 minutes. bge-reranker-base on hybrid only, about 125k pairs, about 30 to 60 minutes. These are guesses; the first 50 queries will tell us the real speed.

**How we will know it worked:** reranking beats the hybrid on SciFact by at least 1 nDCG@10 point, and we can say at which depth the gain stops being worth the extra time. If MiniLM *loses* to the hybrid, that is a real result, not a failure: it shows the domain-mismatch point from the papers.

**Write-up:** `reports/05_reranking.md`, same style as the fusion report.

## 6. Decisions (Nov 4)

- Run models on the M1's GPU (MPS) for speed; also time one setting on CPU.
- Rerank BM25, dense and the hybrid. Tuan asked for the hybrid after RRF; our best hybrid is convex, so MiniLM runs over both (cheap, and it shows whether the fusion choice still matters after reranking). That is common practice: BM25 + reranker is the original pattern, dense + reranker is the usual RAG setup, hybrid + reranker is what search vendors now recommend.
- No paid API for now; the code stays open to adding one (see section 4).
- Report the reranker alone for now; no score mixing (Nov 4). Mixing is not the industry default (most systems just use the reranker score for the top N), but a known research trick ("score interpolation", e.g. Birch, Yilmaz et al. 2019) that some engines support, e.g. Vespa's phased ranking. It can be added later from the saved scores.
- Start small: MiniLM first; bge-reranker-base only after MiniLM works. No third model for now.

## 7. Original open questions

1. **CPU or Apple GPU (MPS) for timing?** MPS is several times faster for the cross-encoder. I suggest reporting MPS as the main number and CPU for one setting, so the "CPU-only" scope claim stays true. OK?
2. **Rerank all three first stages, or only the hybrid?** All three with MiniLM shows how the gain depends on first-stage quality (a nice finding); hybrid only saves about 15 minutes. I suggest all three for MiniLM, hybrid only for bge.
3. **Do you want a paid API comparison (Cohere Rerank)?** It costs a little money and sends the datasets' text to Cohere. I suggest skipping it.
4. **Is the score-mixing sweep (C3) a fair addition?** It changes Block C slightly. I have added it to the outline as proposed; say if you'd rather drop it.
5. **Optional third model:** monoT5 (classic in papers) or bge-reranker-v2-m3 (newer, likely stronger, slower)? Only if Wednesday has time left.
