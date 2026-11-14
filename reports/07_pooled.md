# 7. A harder haystack: ReAct and IRCoT on 66k paragraphs

**In short:** we searched the same 300 HotpotQA questions over 66,581 paragraphs
instead of 2,957, so each gold paragraph now hides among 22 times more
look-alikes. One search suffered most: SingleRAG lost 2.1 F1 points and its gold
paragraphs fell from 0.888 to 0.857. Both agents lost only 0.5 to 1.7 points and
still beat one search by 6 to 7 points. **IRCoT and ReAct are still level:**
F1 0.763 against 0.754, a gap of +0.9 points with a 95% range of -2.1 to +3.9.
IRCoT does find more: it saw both gold paragraphs on 39 questions where ReAct did
not, and the reverse happened on 7. That extra finding barely shows in the answers. It
also costs 1.5 times as much: 4.1 s and $0.31 for 300 questions, against 2.8 s
and $0.21 for ReAct. All five runs together cost at most $1.12.

## The question

Report 6 ended on a doubt. In the 3k-paragraph corpus, one search already finds
0.888 of the gold paragraphs, so searching again has little to fix, and IRCoT and
ReAct could not be told apart. HotpotQA's own dev set gives a harder test for
free: pool the paragraphs of all 7,405 dev questions and keep only our 300
questions. The distractors are still Wikipedia paragraphs picked to look like the
gold ones, now from 7,405 questions instead of 300.

## Setup

Everything is the same as report 6 except the corpus:

- **Data:** the same 300 dev questions (239 bridge, 61 comparison), golds and
  answers unchanged. Corpus: the paragraphs of all 7,405 HotpotQA dev questions,
  deduplicated by title: **66,581 paragraphs** (dataset name `hotpotqa-pooled`).
- **LLM:** `deepseek-flash`, thinking off, temperature 0, replies cached on disk.
- **Search:** hybrid (BM25 + bge-small, convex α 0.5) or BM25 alone, top 5 per search.
- **Agents:** unchanged from report 6: SingleRAG (one search), ReAct (up to 6
  turns), IRCoT (up to 8 reasoning steps, 15 paragraphs, separate reader).
- **Runs** at commit 7d6dd66 on branch `phase2-pooled` (built on `phase2-ircot`),
  Nov 14, 2026, off-peak.

| Run | Same as | Search |
|---|---|---|
| F2 SingleRAG, pooled | E2 | hybrid |
| F4 ReAct, pooled | E4 | hybrid |
| F5 ReAct BM25, pooled | E5 | BM25 |
| F6 IRCoT, pooled | E6 | hybrid |
| F7 IRCoT BM25, pooled | E7 | BM25 (the paper's setup) |

Metrics are those of report 6: EM, F1, lenient, gold seen (share of the 2 gold
paragraphs the LLM was shown), searches, seconds and cost per question. Every
difference below is paired over the same questions: a 95% bootstrap range for F1
and EM (10,000 resamples), and a sign test on EM. A range that includes 0 means
the difference could be noise.

## F0: how good is one search now?

| Search | Recall@2 | Recall@5 | Recall@10 | Recall@5 on 3k (E0) |
|---|---|---|---|---|
| BM25 | 0.537 | 0.707 | 0.783 | 0.750 |
| Dense | 0.692 | 0.820 | 0.852 | **0.897** |
| Hybrid (convex α 0.5) | **0.692** | **0.857** | **0.895** | 0.888 |

Two things changed. All three lost recall, dense the most (recall@10 0.940 →
0.852). And **hybrid now beats dense**: on the small corpus dense was slightly
ahead, but with 22 times more look-alikes, BM25's exact name matches start to
help. That fits phase 1, where hybrid won on SciFact and NFCorpus. Report 6's guess
that "α tuned on BEIR may not transfer" was really about the corpus being easy.

## Results

| Run | EM | F1 | Lenient | Bridge F1 | Comparison F1 | Gold seen | Searches / q | Seconds / q | Cost (300 q) |
|---|---|---|---|---|---|---|---|---|---|
| SingleRAG, pooled | 0.550 | 0.696 | 0.700 | 0.681 | 0.756 | 0.857 | 1 | 1.2 | $0.076 |
| ReAct BM25, pooled | 0.587 | 0.750 | 0.767 | 0.753 | 0.738 | 0.903 | 1.87 | 2.9 | $0.195 |
| ReAct, pooled | 0.593 | 0.754 | 0.770 | 0.754 | 0.753 | 0.918 | 1.80 | 2.8 | $0.208 |
| IRCoT BM25, pooled | 0.583 | 0.755 | 0.773 | 0.751 | **0.771** | 0.927 | 2.98 | 4.1 | $0.337 |
| IRCoT, pooled | **0.597** | **0.763** | **0.783** | **0.763** | 0.763 | **0.972** | 2.96 | 4.1 | $0.307 |
| *3k corpus, for reference* | | | | | | | | | |
| SingleRAG | 0.577 | 0.717 | 0.723 | 0.704 | 0.767 | 0.888 | 1 | 1.2 | $0.075 |
| ReAct | 0.603 | 0.759 | 0.777 | 0.767 | 0.727 | 0.935 | 1.72 | 2.9 | $0.176 |
| IRCoT | 0.620 | 0.778 | 0.793 | 0.782 | 0.760 | 0.983 | 2.90 | 4.8 | $0.262 |
| Oracle | 0.643 | 0.810 | 0.833 | 0.815 | 0.793 | 1.000 | 0 | 1.1 | $0.036 |

Costs are an upper bound: they use peak prices (these runs were off-peak, at half
price) and count replies served from our disk cache. Seconds are the LLM's reply
times plus search times for one question, with 6 questions in parallel.

### How much did the bigger corpus cost each method?

Pooled minus 3k corpus, F1 points (95% range):

| Method | All 300 | Bridge (239) | EM |
|---|---|---|---|
| SingleRAG | -2.1 (-4.5 to +0.2) | -2.3 (-5.3 to +0.4) | -2.7 (-5.3 to 0.0) |
| ReAct, hybrid | -0.5 (-2.5 to +1.4) | -1.3 (-3.6 to +0.8) | -1.0 (-3.3 to +1.0) |
| ReAct, BM25 | **-1.7 (-3.5 to -0.1)** | **-2.1 (-4.4 to -0.2)** | -2.0 (-4.0 to 0.0) |
| IRCoT, hybrid | -1.5 (-3.2 to +0.1) | -1.9 (-4.2 to +0.1) | **-2.3 (-4.7 to -0.3)** |
| IRCoT, BM25 | -1.3 (-3.4 to +0.8) | -2.1 (-4.6 to +0.2) | -2.0 (-4.7 to +0.7) |

### Who beats whom on the pooled corpus?

First run minus second, in points (95% range); sign test on EM (questions won–lost):

| Comparison | F1 all | F1 bridge | F1 comparison | EM | Sign test |
|---|---|---|---|---|---|
| IRCoT − ReAct (hybrid) | +0.9 (-2.1 to +3.9) | +0.9 (-2.5 to +4.2) | +0.9 (-5.9 to +7.8) | +0.3 (-3.3 to +4.0) | 17–16, p = 1.0 |
| IRCoT − ReAct (BM25) | +0.5 (-2.6 to +3.5) | -0.2 (-3.5 to +3.1) | +3.3 (-3.5 to +10.1) | -0.3 (-4.3 to +3.7) | 17–18, p = 1.0 |
| IRCoT − SingleRAG | **+6.7 (+3.7 to +9.8)** | **+8.2 (+4.7 to +11.9)** | +0.6 (-3.9 to +4.8) | **+4.7 (+1.3 to +8.3)** | 21–7, p = 0.01 |
| ReAct − SingleRAG | **+5.8 (+2.1 to +9.6)** | **+7.3 (+3.1 to +11.7)** | -0.3 (-7.0 to +6.3) | +4.3 (0.0 to +8.7) | 28–15, p = 0.07 |
| IRCoT BM25 − IRCoT hybrid | -0.8 (-2.8 to +1.3) | -1.2 (-3.6 to +1.2) | +0.9 (-1.8 to +4.9) | -1.3 (-3.7 to +1.0) | 5–9, p = 0.4 |
| ReAct BM25 − ReAct hybrid | -0.4 (-2.0 to +1.1) | -0.1 (-1.9 to +1.6) | -1.5 (-4.9 to +0.3) | -0.7 (-2.0 to +0.7) | 1–3, p = 0.6 |

## What we learned

1. **The agents absorb a harder corpus; one search does not.** SingleRAG lost
   2.1 F1 points and 2.7 EM points, with 82 questions now missing a gold
   paragraph. ReAct with hybrid search lost only 0.5 points: it searched a
   little more (1.80 against 1.72 per question) and still saw 0.918 of the gold
   paragraphs. The agents' lead over one search grew a little: on the 3k corpus
   ReAct was +4.2 over SingleRAG and IRCoT +6.1; here they are +5.8 and +6.7, both
   clearly real on bridge questions.
2. **IRCoT finds more, but answers about the same as ReAct.** IRCoT missed a gold
   paragraph on 15 questions, ReAct on 47. IRCoT saw both golds on 39 questions
   where ReAct did not, and the reverse happened on 7. Yet the two disagree on EM for only 33
   questions, 17 to 16. ReAct's searching mostly reaches what the answer needs, and
   the extra paragraphs IRCoT collects often are not the deciding ones.
3. **Where they differ, it is wording and stopping, not search.** In all three of
   the first IRCoT wins on EM, both runs had both gold paragraphs and ReAct's
   answer was right but too long: "Q (Charles Fraser-Smith was the inspiration)"
   against gold "Q"; "Labor union leader (Teamsters president Jimmy Hoffa)" against
   "Teamsters leader"; "2014 New Year Honours" against "2014". ReAct's wins look
   like report 6's. On "What wrestling team is Mathew Thomas Rehwoldt part of?",
   IRCoT saw both golds but stopped at "SmackDown", while ReAct followed up on
   "Aiden English tag team partner" and got The Vaudevillains. IRCoT also loses
   on wording: "Attorney General for England and Wales" against gold "Attorney
   General".
4. **BM25 alone is still enough for an agent.** Even at 66k paragraphs, where
   BM25's recall@5 is 0.707 against hybrid's 0.857, swapping the tool changed
   the agents' F1 by less than a point (ReAct -0.4, IRCoT -0.8, both noise). The
   agent makes up for a weaker tool by searching again (ReAct BM25: 1.87 searches
   against 1.80). The bigger corpus does show up for BM25 agents compared with
   their own 3k runs: ReAct BM25 lost 1.7 points, just outside the noise.
5. **IRCoT costs 1.5 times more for the same answers.** Its 9,000 input tokens per
   question against ReAct's 3,000 cost $0.31 against $0.21 for 300 questions
   (prefix caching saves much of it), and it takes 4.1 s against 2.8 s. It always
   searches at least twice (only 52 questions stop at 2); ReAct answered 106
   questions after one search.
6. **The gold answers still cap everyone.** The best pooled run reaches EM 0.597
   but lenient 0.783. As in report 6, many "misses" are full names, wordier
   answers or golds that are whole sentences. A firmer short-answer prompt would
   likely move EM more than any change of search.

## Limits

- One LLM, one seed, 300 questions; differences under about 3 to 4 points
  overall, or 7 to 8 on comparison questions, are within the noise. We compared
  many pairs without correcting for that.
- 66k paragraphs is harder than 3k but far from all of Wikipedia (5.2M), where the
  IRCoT paper found its large gains with BM25. Our distractors are HotpotQA's own,
  chosen per question, so the pooled corpus is denser in look-alikes than a random
  66k but still contains every gold paragraph by construction.
- Dense search crashed (segfault) on the Mac until we ran with
  `OMP_NUM_THREADS=1`, an OpenMP clash between PyTorch and FAISS. All pooled runs
  used one thread, so their dense search times (about 36 ms per query) are slower
  than they need to be. The code does not set this yet.
- Some LLM replies came from the disk cache: ReAct's first turn does not depend on
  the corpus, so all pooled ReAct runs reused it. The answers are the same, and
  the seconds column uses each reply's original time.

## Next

A firmer short-answer prompt (or a short-answer step after the reader) for all
agents, since wording now costs more than search; set `OMP_NUM_THREADS=1` in code
for FAISS on macOS; then phase 3 reruns SingleRAG, ReAct and IRCoT on local Qwen.
Before that, merge `phase2-ircot` and `phase2-pooled` into main.

Reproduce (in a worktree of branch `phase2-pooled`, with `OMP_NUM_THREADS=1` on macOS):
`for c in bm25 dense hybrid; do uv run lab search configs/search/hotpot_pooled_$c.yaml; done`,
then `uv run --env-file .env lab agent configs/agents/<run>_pooled.yaml --workers 6`
for `single_rag`, `react_hybrid`, `react_bm25`, `ircot_hybrid` and `ircot_bm25`.
Paired tests: `uv run python -m lab.agents.compare <run A> <run B> --dataset hotpotqa-mini --metric f1`
(or `--metric em` for the sign test); all of them are in `results/agents/block_f_compare.txt`.
Scores: `results/agents/scores.csv` (rows with dataset `hotpotqa-pooled`); every step of
every question: `results/agents/traces/<run>.jsonl`.
