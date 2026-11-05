# Review: cross-encoder reranker

Reviewed Nov 5, 2026: branch `cross-encoder-reranker` (latest `525b3c2`), as merged into `integrate-reranker-agents`.

**Verdict: the code is correct, the numbers hold up, and the conclusion stands.** Reranking did not clearly beat the hybrid, so hybrid convex alone should stay the default. The review found one real problem, which only appears when this branch is combined with the agents branch. It is fixed on the combined branch.

## What I checked

I recomputed the results from the saved rankings instead of relying on the report.

| Check | Result |
|---|---|
| nDCG@10 of all 26 reranked rows, from saved rankings, against `results/scores.csv` | No mismatches |
| Recall@100 unchanged by reranking, as a reorder must leave it | True for all 26 rows |
| Depth rule on the 4 hybrid convex rows with MiniLM and bge at depth 20 | Same documents in the top 20, and everything below in its old order, on all 623 queries |
| Pairs scored | C2 is 12,460 (6,000 + 6,460) and C1 is 101,159 (52,998 + 48,161), as reported |
| Better / worse query counts | All 4 match the report |
| 95% bootstrap ranges (my own script, 10,000 resamples) | Within 0.1 points of the report |
| The 1-point goal | Missed: bge gains 0.79 points on SciFact, range -1.1 to +2.6 |
| Live search against offline rerank, MiniLM at depth 50, on the combined branch | Same top 10 on 25 of 25 SciFact queries |
| Every number in the report's tables, against `scores.csv` and `rerank_timing.csv` | All match |
| All 10 fixed-or-broke query examples, positions and nDCG@10 | All match |
| Flaxseed example: bge's new first result is unlabeled | True |
| Saved MiniLM scores against plain `transformers` on CPU, 64 random pairs | Largest difference 0.000006 |
| The two plots | Match `scores.csv` |
| Tests, including the ones that need saved rankings | All pass on the combined branch |

I also read `reorder`, the score cache and the timing code and found no bugs. Scoring the top N only, as Tuan asked in the thread, is what the code does: `rerank` scores `hits[:depth]`.

I did not rerun C1 or C2, or redo the live MiniLM run on all 300 queries.

## Issues

### Fixed on the combined branch

**1. High: merging could silently break the live reranker.** This branch made `run_experiment` call `searcher.reranker.index(corpus)`. The agents branch replaced that area with `Searcher.index(corpus)`, which only indexes the retrievers. Taking the agents side of the conflict would have left the cross-encoder with no document text, so any live config with a reranker would crash with a `KeyError` on its first search. `lab rerank` and the published results are not affected. `Searcher.index` now indexes the reranker too.

**2. Medium: no test covered that path.** The live-against-offline test calls `reranker.index` directly, so it would not have caught issue 1. I added `test_searcher_index_gives_the_reranker_its_text`.

**3. Low: `rerank_offline.py` still used `load_beir`.** The rest of `lab/search` moved to `load_data`, so `lab rerank` would have failed on HotpotQA. It now uses `load_data`. BEIR results don't change.

### Still open

**4. Medium: some evidence in the report can't be regenerated from the repo.** The better/worse counts, the bootstrap ranges, the query examples and the live-run comparison (0.6949, 539 ms against 478 ms) came from scripts or runs that were not kept. The live run has no row in `scores.csv` and no saved ranking in the reranker worktree. The first three reproduce closely, so I trust them, but they should come from a small script in the repo. The report now says this.

**5. Low: bge's depth rests on a very small difference.** Depth 20 was called the best for hybrid convex, but on SciFact it beat depth 50 by only 0.0004 (0.6953 against 0.6949), and it was chosen from MiniLM's scores on the same queries. The report discloses that bge ran at one depth only, and it now also gives the 0.0004 margin. The result could differ at depth 50, which takes about 40 more minutes. Since the gain would still need to clear the 1-point goal at about 6 seconds per query or more, I would not run it unless you want the comparison for its own sake.

**6. Low: the timings are rough.** The report says this already: 50 queries, a busy Mac, and swap nearly full during the bge run. Quote them as "about 200 ms" and "about 2.7 s", not to the millisecond.

## Is the science sound?

Yes, within its limits. The report separates what is clear (MiniLM hurts on SciFact, -4.1 points) from what could be noise (the other three changes). It presents the training-data mismatch as a likely cause, not a tested one. These are one run on two small datasets, and the depth was picked on the same queries it reports, which the report also says.

## Recommendation

Merge. Treat issue 4 as a small follow-up, and don't run more bge depths unless you're curious.
