# 6. An LLM that searches: ReAct on HotpotQA

**In short:** letting the LLM run its own searches (ReAct) beats one search with
the question on two-step questions: F1 0.767 vs 0.704 on bridge questions, 0.759
vs 0.717 overall. It closes about half the gap between one search and perfect
search (the oracle, F1 0.810). A weaker search tool (BM25 alone) did as well as
hybrid search, because the agent makes up for misses by searching again. All
five runs on 300 questions cost at most $0.49 with DeepSeek's `deepseek-flash`.

## The question

Phase 1 answers "which paragraphs are relevant?". Here an LLM has to answer the
question itself, and many HotpotQA questions need two facts, the second
depending on the first: "When was the actor who plays Marius Josipovic in
Sneaky Pete born?" needs the actor's name before you can look up the birthday.
One search with the whole question often finds only the first half.

## Setup

- **Data:** 300 questions from HotpotQA's dev set (distractor setting, fixed
  seed): 239 *bridge* questions (find A, then use A to find B) and 61
  *comparison* questions ("which was born first, X or Y?"). Their paragraphs,
  pooled, make a corpus of 2,957 Wikipedia paragraphs; each question has 2 gold
  paragraphs among them.
- **LLM:** `deepseek-flash` (DeepSeek-V4.1-Flash-1017) through its OpenAI-style
  API, thinking off, temperature 0. Every reply is cached on disk.
- **Search:** phase 1's hybrid search (BM25 + bge-small, convex α 0.5), top 5
  paragraphs per search; BM25 alone for E5.
- **All runs at commit 8bd8be0**, Nov 5, 2026.

| Run | What the LLM gets |
|---|---|
| E1 Closed-book | The question only: what it knows from memory |
| E2 SingleRAG | The question + one search with the question, top 5 paragraphs |
| E3 Oracle | The question + the 2 gold paragraphs: the ceiling if search were perfect |
| E4 ReAct, hybrid | Tools `search(query)` and `finish(answer)`; it decides what to search, up to 6 turns |
| E5 ReAct, BM25 | Same, with a BM25-only search tool |

**Metrics.** Exact match (EM) and F1 (word overlap) with HotpotQA's official
cleanup. *Lenient*: one cleaned answer contains the other as whole words; not
official, shown because HotpotQA's gold answers are sometimes a full name or a
sentence (see below). *Gold seen*: share of the 2 gold paragraphs the LLM was
shown, which separates "search failed" from "reading failed".

## E0: how good is one search?

| Search | Recall@2 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.555 | 0.750 | 0.893 |
| Dense | **0.755** | **0.897** | 0.940 |
| Hybrid (convex α 0.5) | 0.712 | 0.888 | **0.943** |

Unlike SciFact and NFCorpus, hybrid does not beat dense here. The α tuned on
BEIR may not transfer to Wikipedia questions, though we did not sweep α on this
data. E2 and E4 still use hybrid, so they did not get the best single search. One search already finds both
gold paragraphs for most questions, so this small corpus is on the easy side.

## Results

| Run | EM | F1 | Lenient | Bridge F1 | Comparison F1 | Gold seen | Searches / q | Seconds / q | Cost (300 q) |
|---|---|---|---|---|---|---|---|---|---|
| Closed-book | 0.420 | 0.555 | 0.537 | 0.530 | 0.656 | n/a | 0 | 1.2 | $0.022 |
| SingleRAG | 0.577 | 0.717 | 0.723 | 0.704 | **0.767** | 0.888 | 1 | 1.2 | $0.075 |
| ReAct, hybrid | 0.603 | 0.759 | 0.777 | 0.767 | 0.727 | 0.935 | 1.72 | 2.8 | $0.176 |
| ReAct, BM25 | 0.607 | 0.767 | 0.787 | 0.774 | 0.738 | 0.923 | 1.78 | about 2.8* | $0.176 |
| Oracle | **0.643** | **0.810** | **0.833** | **0.815** | 0.793 | 1.000 | 0 | 1.1 | $0.036 |

Costs are an upper bound: peak-hour prices, DeepSeek's prefix cache made some
input cheaper than counted, and replies served from our own disk cache still
count (about $0.04 of the BM25 run). Seconds are per question with 6 questions
in parallel.

*`results/agents/scores.csv` says 1.65 s, which is too low. A ReAct question's
first turn is the same with either search tool, so all 300 first turns of this
run came from the disk cache, already filled by the hybrid run. Adding back one
average reply (1.18 s) gives 2.83 s, so the two tools take about the same time.

## What we learned

1. **Memory already gets 42%.** DeepSeek knows a lot of Wikipedia. Search adds
   16 EM points on top (SingleRAG), and ReAct about 3 more.
2. **ReAct's gain is on bridge questions, as expected.** Bridge F1 goes 0.704 →
   0.767; the gold paragraphs it saw go 0.888 → 0.935. Its wins are real
   follow-up searches: for "What wrestling team is Mathew Thomas Rehwoldt a part
   of?" it searched his name, learned his ring name is Aiden English, then
   searched "Aiden English tag team partner" and answered The Vaudevillains
   (SingleRAG answered SmackDown).
3. **On comparison questions ReAct may be slightly worse, or this may be noise**
   (0.727 vs 0.767, a change of -4.0 points with a 95% bootstrap range of -12.0
   to +3.3, on only 61 questions). It searches both sides at once, which is
   right, but its answers are wordier ("Labor union leader (Teamsters president)"
   against gold "Teamsters leader").
4. **The EM gap over SingleRAG is small and noisy.** The two disagree on 44
   questions, 26 to 18 for ReAct; a sign test gives p ≈ 0.3. The F1 and bridge
   numbers do hold up: F1 +4.2 points overall (95% bootstrap range 0.6 to 8.0)
   and +6.3 on bridge questions (2.2 to 10.5). EM alone is not enough to be sure
   on 300 questions.
5. **A weaker search tool did not hurt.** ReAct with BM25 matched ReAct with
   hybrid (EM 0.607 vs 0.603) although its first search is much worse (E0
   recall@5 0.750 vs 0.888): the agent searched a little more (1.78 vs 1.72) and
   reached almost the same gold paragraphs (0.923 vs 0.935). We did not test
   whether better search gives better answers with one search, because SingleRAG
   only ran with hybrid.
6. **The agent searches little.** 37 to 40% of questions get a single search,
   and it almost never goes past 3; it hit the 6-turn limit on 0 and 2 questions.
7. **Even perfect search reaches only 0.643 EM.** Of the oracle's 107 EM
   misses, 57 are right on lenient: the gold is a full name or a sentence ("Béla
   Viktor János Bartók", "Rumi (30 September 1207 – 17 December 1273), was a
   13th-century Persian Sunni Muslim poet"). Some golds look wrong outright
   (Spontini "born before" Mozart). Lenient also over-credits a few ("First Balkan
   War" where the gold names the Slavic women the march honors), so the true accuracy lies between the two numbers.

## Limits

- One LLM, one seed, 300 questions; differences under about 4 points overall, or
  about 8 on comparison questions alone, can be noise.
- The corpus is small (2,957 paragraphs), so search is easy. Pooling all dev
  questions' paragraphs (~66k) would make search, and the agent's job, harder.
- The traces record little of the model's reasoning: with tools on, it mostly
  calls them without writing a thought.

## Next

IRCoT (code-driven search loop) on the same 300 questions as the rival to
ReAct; a prompt that asks for a short answer more firmly; the 66k-paragraph
corpus; then phase 3 reruns E2 and E4 on local Qwen.

Reproduce: `for c in bm25 dense hybrid; do uv run lab search configs/search/hotpot_$c.yaml; done`,
then `uv run --env-file .env lab agent configs/agents/<run>.yaml --workers 6`.
Scores: `results/agents/scores.csv`; every step of every question:
`results/agents/traces/<run>.jsonl`.
