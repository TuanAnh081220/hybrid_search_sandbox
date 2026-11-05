# Review: phase 2 agents on HotpotQA

Reviewed Nov 5, 2026: branch `phase2-agents` (latest `205e671`) plus `reports/06_agents.md`, as merged into `integrate-reranker-agents`.

**Verdict: the code is sound and every score reproduces, so it is fine to merge.** The main finding holds: ReAct beats one search on F1, and the gain comes from bridge questions. I went through `reports/06_agents.md` claim by claim and corrected it: the ReAct BM25 time, an untested claim, noise presented as a result, a bad example and a reproduce command that fails. The code behind the timing problem is not fixed yet.

## What I checked

I recomputed everything from the committed traces and the HotpotQA data. I made no LLM calls.

| Check | Result |
|---|---|
| EM, F1, lenient, gold seen and cost for all 5 runs against `results/agents/scores.csv` | All match |
| `lab agent --rescore` for all 5 runs on the combined branch | `scores.csv` unchanged, byte for byte |
| Data: 300 questions, 239 bridge and 61 comparison, 2,957 paragraphs | As reported |
| Exactly 2 gold paragraphs per question, all in the corpus | True for all 300 |
| Paragraph ids (a hash of the title) never merge different text | No collisions |
| SingleRAG saw exactly the E0 hybrid top 5 | True on 300 of 300, so E0 and E2 agree |
| Errors and empty answers | None. 2 questions hit the step limit, as reported |
| Sign test on EM: 26 to 18 | p = 0.29, as reported |
| Oracle: 107 EM misses, 57 right on lenient | As reported |
| "Searches both sides at once" on comparison questions | Yes: about 90% of them made 2 or more searches within one turn |
| Report's quoted examples (Rehwoldt, Teamsters, Bartók, Rumi, Spontini) against traces and golds | All correct |
| About 66k paragraphs if all dev questions are pooled | 66,581 |
| API key in the repo or traces | None found, and `.env` is not tracked |
| Tests, on the combined branch | All pass, using a scripted LLM with no network |

The scoring code follows HotpotQA's official rules as I know them, and the tests use cases from that script. I did not compare it line by line against the official file.

## Issues

### Corrected in the report

**1. Medium: the ReAct BM25 time is wrong (1.6 s per question). It should read about 2.8 s, the same as hybrid.** The table makes BM25 look nearly twice as fast, but that comes from our LLM cache:

- A ReAct question's first turn has no search results in it yet, so the request is the same for both search tools. The first search query was identical on all 300 questions.
- The hybrid run went first, so all 300 first turns of the BM25 run came from the disk cache at almost no time.
- Adding one average LLM reply back gives 1.65 + 1.18 = 2.83 s, against 2.80 s for hybrid.

The cause is in the code. `Recorder` measures wall-clock time, while `lab/llm/cache.py` says a cache hit keeps its original time "so timings stay real". The saved reply time is never used, so timing is wrong whenever a run reuses cached replies. To fix it, add up `reply.seconds` in the trace. The report's table now has the corrected time and a note. The code fix is still open.

**2. Medium: "better search gives better answers with one search" was never tested.** The sentence is in point 5 of the report. SingleRAG only ran with hybrid search, so there is nothing to compare it with. The outline's question "does better search give better answers?" is only answered for ReAct. A SingleRAG run with BM25 and one with dense would test it, for about $0.15 at the prices in `configs/llm/deepseek.yaml`.

**3. Medium: some differences are presented as findings when they could be noise.** The paired 95% bootstrap ranges below are mine, with 10,000 resamples, in F1 points unless marked.

| Comparison | Change | Range | Reading |
|---|---|---|---|
| ReAct hybrid vs SingleRAG, all | +4.2 | 0.6 to 8.0 | Probably real, but the low end is small |
| Same, bridge (239) | +6.3 | 2.2 to 10.5 | Real |
| Same, comparison (61) | -4.0 | -12.0 to 3.3 | **Could be noise** |
| Same, EM | +2.7 EM | -1.7 to 7.0 | Could be noise, as the report says |
| ReAct BM25 vs hybrid | +0.8 | -0.7 to 2.4 | No difference found |
| Oracle vs ReAct hybrid | +5.1 | 2.2 to 8.3 | Real |

So "on comparison questions ReAct is slightly worse" should say it may be noise. The report's limit of "differences under about 3 points are noise" is also too generous. The range is about ±4 points on all 300 questions and about ±8 on comparison questions alone. "A weaker search tool did not hurt" fits the data, but only for ReAct on this small corpus.

### Other findings

**4. Low: "the α tuned on BEIR does not transfer" is a guess.** No α sweep ran on HotpotQA. Dense does beat hybrid at finding the gold paragraphs: both are in the top 5 for 80.3% of questions against 78.3%, and recall@2 is 0.755 against 0.712. So E2 and E4 used a tool that was not the best one for this data. `lab fuse` could test the α idea with no LLM cost.

**5. Low: $0.49 is an overestimate.** Cached replies still count their tokens, so about $0.04 of the BM25 cost was never paid. The runs also appear to have been off-peak (about 05:30 to 05:45 UTC, outside the peak hours in the plan), when prices are half those in the config. If so, the real cost is nearer $0.22. Your DeepSeek balance can confirm that. The report's "upper bound" is still true.

**6. Low: cut-off replies aren't recorded.** One reply reached the 512-token limit, and traces don't store the reason a reply stopped, so such cases can't be told apart from normal answers. Empty answers would show up, and there are none.

**7. Low: the agent's limit is on turns, not searches.** The model can ask for several searches in one turn, and one question reached 10 searches. The implementation plan says "up to 6 searches", while the report correctly says 6 turns. If a turn contains both a search and `finish`, the answer is taken without reading the search result. I did not measure how often that happens.

**8. Low: two small errors in the report, corrected.** "Betsy Ross flag" was given as lenient over-crediting, but the question asks for a flag, so that answer is right and the gold is the odd one. The reproduce command passed three configs to `lab search`, which takes one, and fails with an error.

**9. Low: tidying.** The 10-question trial `react_hybrid_n10` sits in `scores.csv` beside the real runs, and the `"llm"` step kind is declared but never used.

### Fixed on the combined branch

- `reports/06_agents.md` was not committed. It is now in, and its hash matches the checked text (`e9d721b0512f356a`).
- The README still said `agents` depends on `inference` and that the API client lives there. It also had no link to report 6 and no mention of `lab/llm`, `configs/agents` or `results/agents`. All of that is updated.

## Is the science sound?

The setup is fair: the same questions, model and search settings across runs, with closed-book and Oracle as the floor and ceiling. The report discloses its main limits: one model, one seed, 300 questions, a small and easy corpus, and strict scoring against gold answers that are sometimes full sentences. The conclusion I would state today is: **ReAct finds more of the gold paragraphs (0.935 against 0.888) and gets a higher F1 on bridge questions. EM alone can't confirm the gain on 300 questions.**

## Recommendation

Merge. The remaining work is the timing fix in the code, plus the SingleRAG runs from issue 2 if you want that question answered.
