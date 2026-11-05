# 4. Combining BM25 and dense: fusion

**In short:** merging the two result lists ("fusion") beats both retrievers on
both datasets. The best method, a weighted average of scores, reaches nDCG@10
0.736 on SciFact (+2.3 points over dense) and 0.365 on NFCorpus (+2.2), at
almost no extra cost beyond running both.

## The idea

Both retrievers return a ranked list for the same query. Fusion merges the
two lists into one. A document both rank high is probably right; a document
only one finds still gets a chance.

We tried two methods:

| | RRF (reciprocal rank fusion) | Convex combination |
|---|---|---|
| Uses | Only positions in each list | The actual scores |
| How | Each list gives a document a vote of 1 / (k + position); add the votes | Rescale each list's scores to 0 to 1, then take a weighted average |
| Knob | k (default 60), how much the very top counts | α, the weight on dense (0 = BM25 only, 1 = dense only) |
| Needs tuning? | No, the default works | Yes, α has to be chosen |

Small example with RRF, k = 60: BM25 returns [A, B, C], dense returns
[B, D, A]. B gets 1/62 + 1/61, A gets 1/61 + 1/63, so B comes first: both
lists rank it near the top.

## Results

| Dataset | Setup | nDCG@10 | Recall@100 | ms per query |
|---|---|---|---|---|
| SciFact | BM25 | 0.676 | 0.913 | 1 |
| SciFact | Dense | 0.713 | 0.942 | 20 |
| SciFact | Hybrid, RRF (k 60) | 0.719 | 0.965 | 19 |
| SciFact | Hybrid, convex (α 0.5) | **0.736** | **0.965** | 20 |
| NFCorpus | BM25 | 0.318 | 0.246 | 1 |
| NFCorpus | Dense | 0.343 | 0.311 | 17 |
| NFCorpus | Hybrid, RRF (k 60) | 0.361 | 0.315 | 16 |
| NFCorpus | Hybrid, convex (α 0.5) | **0.365** | 0.315 | 18 |

Latency of the hybrid is about the same as dense alone: BM25 adds 1 ms and the
merge itself is too fast to measure.

## What we learned

**1. Hybrid wins, but not on every query.** Against dense alone, hybrid is
better on 54 SciFact queries and worse on 44; on NFCorpus, better on 101 and
worse on 74. It is a better bet on average, not a free win everywhere. On
NFCorpus it even puts 29 right documents into the top 10 that neither
retriever had there alone.

**2. The weight α matters; the best is around the middle.**

![nDCG@10 against alpha on SciFact](../results/plots/fusion_alpha_scifact.png)

The curve is a hill: pure BM25 (α = 0) and pure dense (α = 1) at the ends,
best results at α = 0.5 to 0.7. It leans toward dense because dense is the
stronger retriever. NFCorpus looks the same
([plot](../results/plots/fusion_alpha_nfcorpus.png)).

**3. The chosen α is not overfitted.** Picking α on the same queries we report
can flatter the result. So we checked: the best α for SciFact (0.5) scores
0.3646 on NFCorpus, almost the 0.3660 of NFCorpus's own best. One setting
works for both.

**4. RRF is the safe default.** Changing k from 1 to 100 moves RRF by under 1
point. It needs no tuning and still beats dense alone. Convex is better when
you can tune α on some labeled queries.

**5. A bug the checks caught.** Our first convex version scored worse than
BM25 at α = 0, which should equal BM25 exactly. Cause: when BM25 found only a
few documents for a query, documents it missed were tied with ones it found.
After the fix, NFCorpus improved from 0.361 to 0.366. The "ends of the curve
must match the baselines" check is now a test.

## Next

The reranker rereads the top 20 to 100 results with a slower model. On SciFact,
96.5% of the right papers are already in the top 100, so there was room to move
them up. See [what happened](05_reranking.md).

How to reproduce:

```bash
uv run lab fuse configs/search/tuning/fusion.yaml   # try all 27 settings, seconds
uv run lab plot fusion
uv run lab search configs/search/hybrid_convex.yaml # the chosen setting, live
```

All settings tried: `results/tuning/fusion.csv`.
