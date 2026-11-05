# 5. Rereading the top results: reranking

**In short:** reranking did not clearly beat the hybrid, so we keep hybrid
convex alone as the default. MiniLM made it worse on SciFact, from nDCG@10
0.736 to 0.695. The larger bge-reranker-v2-m3 reached 0.744, a gain of 0.8
points that misses our 1-point goal and is within noise. It also takes about
2.7 seconds per query instead of 20 ms, and it lost 0.9 points on NFCorpus.

## The idea

A first-stage search looks at the query and each document separately. A
cross-encoder reads them together and gives one relevance number. That costs
one model run per pair, so it only sees the top N results, where N is the
**depth**. It sorts those N by the new score and leaves the rest in place.

It can never add a missed document, so Recall@100 stays the same as the first
stage. We checked that it does, in every row. So we judge it on nDCG@10, MRR@10
and time.

We tried two models:

| | MiniLM (C1) | bge-reranker-v2-m3 (C2) |
|---|---|---|
| Size | 22M parameters | 0.6B parameters, about 2.3 GB |
| Reranks | BM25, dense, hybrid RRF, hybrid convex | Hybrid convex |
| Depth | 20, 50, 100 | 20, the best depth for hybrid convex in C1 (by only 0.0004 over depth 50 on SciFact) |
| Pairs scored | 101,159 | About 12,500 |
| Run time on the M1 | About 14 min | About 30 min |

C1 scored fewer pairs than the 249k we planned for, because first stages that
return the same document share its score.

## Results

nDCG@10 for MiniLM at each depth. Higher than "None" means reranking helped.

| Dataset | First stage | None | Depth 20 | Depth 50 | Depth 100 |
|---|---|---|---|---|---|
| SciFact | BM25 | 0.676 | 0.686 | 0.686 | **0.688** |
| SciFact | Dense | **0.713** | 0.707 | 0.696 | 0.694 |
| SciFact | Hybrid, RRF | **0.719** | 0.698 | 0.694 | 0.686 |
| SciFact | Hybrid, convex | **0.736** | 0.695 | 0.695 | 0.689 |
| NFCorpus | BM25 | 0.318 | 0.344 | 0.350 | **0.351** |
| NFCorpus | Dense | 0.343 | **0.349** | 0.349 | 0.348 |
| NFCorpus | Hybrid, RRF | **0.361** | 0.361 | 0.356 | 0.353 |
| NFCorpus | Hybrid, convex | **0.365** | 0.361 | 0.356 | 0.352 |

Both models on hybrid convex at depth 20, against no reranker. "Better" and
"worse" count queries by nDCG@10. The range is a 95% bootstrap interval on the
change, in nDCG@10 points: if it includes 0, the change could be noise.

| Dataset | Reranker | nDCG@10 | MRR@10 | Better / worse | Change in points (range) | ms per query |
|---|---|---|---|---|---|---|
| SciFact | None | 0.736 | 0.701 | | | 20 |
| SciFact | MiniLM | 0.695 | 0.662 | 35 / 62 | -4.1 (-6.4 to -1.6) | 202 |
| SciFact | bge | **0.744** | **0.713** | 48 / 37 | +0.8 (-1.0 to +2.7) | 2,733 |
| NFCorpus | None | **0.365** | 0.577 | | | 18 |
| NFCorpus | MiniLM | 0.361 | **0.586** | 90 / 86 | -0.3 (-1.5 to +0.8) | 206 |
| NFCorpus | bge | 0.356 | 0.557 | 85 / 98 | -0.9 (-2.2 to +0.3) | 2,575 |

Only one of these four changes is clearly more than noise: MiniLM hurts on SciFact.

## What we learned

**1. A reranker can make a good ranking worse.** MiniLM only helps the weaker
first stages, mostly BM25. Its best SciFact result of all is on dense (0.707),
still below dense alone. It was trained on web search questions, while SciFact
queries are scientific claims, such as "Statins decrease blood cholesterol." That
mismatch is the likely cause, though we did not test it directly.

**2. Going deeper does not pay.** On the hybrids, more depth only makes things
worse, because it gives the model more chances to pull a wrong document to the
top. Only BM25 gains, and most of that comes by depth 20 or 50: on NFCorpus,
depth 20 gives +2.6 points, depth 50 +3.2 and depth 100 +3.3. For MiniLM, the
gain stops being worth the time at depth 20, and on the hybrids even depth 20
is not worth it.

![nDCG@10 against time on SciFact](../results/plots/rerank_time_scifact.png)

NFCorpus looks similar on the hybrids
([plot](../results/plots/rerank_time_nfcorpus.png)).

**3. A better model helps a little, at a high price.** bge is the only reranker
above the hybrid on SciFact, but it is about 130 times slower. Its 0.8 points
fall short of our 1-point goal. We only ran it at depth 20, chosen from MiniLM's
results, so a deeper run could score differently.

**4. Fusion matters less after reranking.** Convex beats RRF by 1.7 points on
SciFact without a reranker. With MiniLM at depth 20, RRF is ahead by 0.3, and on
NFCorpus the two are equal. The reranker's order mostly replaces the order it
was given.

**5. NFCorpus has little room to gain.** Only 31.5% of its right documents are
in the top 100, and no reranker can fix the rest.

## Queries it fixed or broke

bge at depth 20 against hybrid convex. "Position" is where the right document
sits, or the first right document if there are several.

| Dataset | Query | Position | nDCG@10 |
|---|---|---|---|
| SciFact | Less than 10% of the gabonese children with Schimmelpenning-Feuerstein-Mims syndrome (SFM) had a plasma lactat... | 11 → 1 | 0.00 → 1.00 |
| SciFact | Vitamin D deficiency effects the term of delivery. | 3 → 1 | 0.50 → 1.00 |
| SciFact | The one-child policy has been successful in lowering population growth. | 3 → 1 | 0.50 → 1.00 |
| NFCorpus | What's Driving America's Obesity Problem? | 4 → 1 | 0.25 → 0.58 |
| NFCorpus | Harvard Physicians' Study II | 4 → 1 | 0.24 → 0.61 |
| SciFact | Tirasemtiv has no effect on fast-twitch muscle. | 1 → 7 | 1.00 → 0.33 |
| SciFact | Statins decrease blood cholesterol. | 4 → 11 | 0.43 → 0.00 |
| SciFact | IFIT1 restricts viral replication by sequestrating mis-capped viral RNAs. | 4 → 12 | 0.43 → 0.00 |
| NFCorpus | myelopathy | 1 → 11 | 1.00 → 0.00 |
| NFCorpus | Flaxseeds & Breast Cancer Survival: Clinical Evidence | 1 → 3 | 0.55 → 0.20 |

Some of these losses may be harsher than they look. For the flaxseed query, bge's
new first result is a paper on flaxseed and breast cancer risk that the labels
do not count as relevant. Labels only mark what human judges chose to rate.

## How far to trust this

**The checks passed.** Saved MiniLM scores match plain `transformers` on CPU to
within 0.00001. A live `lab search` run with MiniLM at depth 50 on SciFact matched
offline `lab rerank` exactly: nDCG@10 0.6949, and the same top 10 on all 300
queries. All tests in `tests/test_rerank.py` pass. The live run and the script for
the better/worse counts and ranges were not kept in the repo; a later review
recomputed the counts and ranges and got the same counts, and ranges within 0.1
points.

**Treat the times as rough.**

- The Mac was busy with other work, and swap was almost full during the bge run,
  so bge may be faster on an idle machine.
- Rerank time comes from about 50 queries per dataset, timed one at a time on
  hybrid convex. The table adds it to each first stage's own time.
- That sum runs a little low: the live run above took 539 ms per query against
  478 ms.

**CPU is usable for MiniLM.** At depth 50 it takes about 820 ms per query on CPU
and 460 ms on the M1's GPU. We did not time bge on CPU.

**The depth was picked on the same queries we report.** That flatters MiniLM, if
anything, and does not change the conclusion.

## Next

The search tool for the agents can use hybrid convex with no reranker, which
keeps searches at about 20 ms.

How to reproduce:

```bash
uv run lab rerank configs/search/tuning/rerank_minilm.yaml  # C1, needs saved first-stage results
uv run lab rerank configs/search/tuning/rerank_bge.yaml     # C2
uv run lab plot rerank
uv run lab search configs/search/hybrid_convex_minilm.yaml  # the reranker live, end to end
```

Timings: `results/tuning/rerank_timing.csv`. Scores are cached in `cache/`, so
adding a depth to a config only scores the new pairs.
