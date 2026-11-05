# 6. An LLM that searches: ReAct and IRCoT on HotpotQA

**In short:** searching more than once beats one search with the question on
two-step questions: on bridge questions F1 is 0.704 with one search, 0.767 with
ReAct (the LLM decides what to search) and 0.782 with IRCoT (our code searches
with each sentence of the LLM's reasoning). Perfect search (the oracle) reaches
0.815. IRCoT and ReAct are level within the noise. IRCoT sees more of the gold
paragraphs (0.983 vs 0.935) but takes 4.8 s per question against 2.9. Better
search matters with one search (BM25 is 5.9 F1 points below hybrid), and stops
mattering once the agent can search again. All nine runs on 300 questions cost at
most $1.14 with DeepSeek's `deepseek-flash`.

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
- **Runs E1 to E5 at commit 8bd8be0**, the SingleRAG variants at 7e87d0a and
  IRCoT at cec1282, all Nov 5, 2026. E1 to E5 were replayed from the disk cache at
  d7b7c63 for the timing fix: no new API calls, same answers.

| Run | What the LLM gets |
|---|---|
| E1 Closed-book | The question only: what it knows from memory |
| E2 SingleRAG | The question + one search with the question, top 5 paragraphs; also with BM25 alone and dense alone |
| E3 Oracle | The question + the 2 gold paragraphs: the ceiling if search were perfect |
| E4 ReAct, hybrid | Tools `search(query)` and `finish(answer)`; it decides what to search, up to 6 turns |
| E5 ReAct, BM25 | Same, with a BM25-only search tool |
| E6 IRCoT, hybrid | Our code searches with the question, then with each reasoning sentence the LLM writes; a separate call reads what was collected and answers |
| E7 IRCoT, BM25 | Same, with BM25 alone, the paper's own setup |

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
| SingleRAG, BM25 | 0.520 | 0.658 | 0.660 | 0.647 | 0.697 | 0.750 | 1 | 1.1 | $0.072 |
| SingleRAG, hybrid | 0.577 | 0.717 | 0.723 | 0.704 | 0.767 | 0.888 | 1 | 1.2 | $0.075 |
| SingleRAG, dense | 0.583 | 0.734 | 0.743 | 0.722 | 0.785 | 0.897 | 1 | 1.1 | $0.068 |
| ReAct, hybrid | 0.603 | 0.759 | 0.777 | 0.767 | 0.727 | 0.935 | 1.72 | 2.9 | $0.176 |
| ReAct, BM25 | 0.607 | 0.767 | 0.787 | 0.774 | 0.738 | 0.923 | 1.78 | 2.9 | $0.176 |
| IRCoT, BM25 | 0.603 | 0.768 | 0.793 | 0.772 | 0.750 | 0.953 | 3.01 | 4.9 | $0.253 |
| IRCoT, hybrid | 0.620 | 0.778 | 0.793 | 0.782 | 0.760 | 0.983 | 2.90 | 4.8 | $0.262 |
| Oracle | **0.643** | **0.810** | **0.833** | **0.815** | **0.793** | 1.000 | 0 | 1.1 | $0.036 |

Costs are an upper bound: peak-hour prices, and replies served from our own disk
cache still count. DeepSeek's prefix cache is counted when it reports one, which
matters most for IRCoT, where 70% of the input repeats. Seconds are the LLM's
reply times plus search times for one question, the same whether a reply came from
the API or from our disk cache; `wall_seconds_per_q` in `results/agents/scores.csv`
has the clock time of the last run instead.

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
   (0.727 vs 0.767, a change of -4.0 points with a 95% bootstrap range of -11.9
   to +3.5, on only 61 questions). It searches both sides at once, which is
   right, but its answers are wordier ("Labor union leader (Teamsters president)"
   against gold "Teamsters leader").
4. **The EM gap over SingleRAG is small and noisy.** The two disagree on 44
   questions, 26 to 18 for ReAct; a sign test gives p ≈ 0.3. The F1 and bridge
   numbers do hold up: F1 +4.2 points overall (95% bootstrap range 0.6 to 8.0)
   and +6.3 on bridge questions (2.2 to 10.5). EM alone is not enough to be sure
   on 300 questions.
5. **A weaker search tool hurts one search, not an agent.** SingleRAG with BM25
   is well below hybrid: F1 -5.9 points (95% bootstrap range -9.8 to -2.3), as
   its gold paragraphs fall to 0.750. Dense, the best single search, is not clearly
   above hybrid (+1.8, range -0.7 to +4.2), which fits their nearly equal recall
   (0.897 vs 0.888). ReAct with BM25 matched ReAct with hybrid (EM 0.607 vs 0.603)
   although its first search is much worse: the agent searched a little more (1.78
   vs 1.72) and reached almost the same gold paragraphs (0.923 vs 0.935). So with
   BM25 an agent adds about 11 F1 points over one search (ReAct +10.9, range +6.9
   to +15.2), and with hybrid about 4 to 6.
6. **The agent searches little.** 37 to 40% of questions get a single search,
   and it almost never goes past 3; it hit the 6-turn limit on 0 and 2 questions.
7. **Even perfect search reaches only 0.643 EM.** Of the oracle's 107 EM
   misses, 57 are right on lenient: the gold is a full name or a sentence ("Béla
   Viktor János Bartók", "Rumi (30 September 1207 – 17 December 1273), was a
   13th-century Persian Sunni Muslim poet"). Some golds look wrong outright
   (Spontini "born before" Mozart). Lenient also over-credits a few ("First Balkan
   War" where the gold names the Slavic women the march honors), so the true accuracy lies between the two numbers.

## IRCoT

IRCoT (Trivedi et al., ACL 2023, https://arxiv.org/abs/2212.10509) takes the
decisions away from the LLM. Our code searches with the question, shows the LLM
the paragraphs and asks for one reasoning sentence, searches with that sentence,
adds the new paragraphs, and repeats until a sentence contains "answer is:" or
after 8 steps, with at most 15 paragraphs. A separate call then answers from the
collected paragraphs. K = 5 per search to match the other runs (the paper tried 2
to 8), and that last call uses SingleRAG's reader prompt. The code is our own,
`lab/agents/ircot.py`; the three demonstrations, all HotpotQA train questions, come
from the [official repository](https://github.com/StonyBrookNLP/ircot) (Apache 2.0).

**One change from the paper.** It used a completion model; we use the chat API. Given
whole reasoning chains as examples, the chat model wrote a whole chain every turn
("fact. So the answer is: X."), and because only the first sentence is kept, it
never got to the answer: 3 of the first 10 questions ran to the 8-step limit. So the
examples show one sentence per turn. After that, 1 of 300 reached the limit. We
found this by reading traces of 10 questions from the same 300 that are scored
below, as planned; the change is to the loop's mechanics, not tuned to any answer.

| IRCoT, hybrid, minus... | All 300: F1 points (95% range) | Bridge (239) | Comparison (61) |
|---|---|---|---|
| ReAct, hybrid | +1.9 (-1.2 to +5.0) | +1.5 (-1.7 to +4.9) | +3.3 (-4.6 to +11.4) |
| SingleRAG, hybrid | **+6.1 (+3.5 to +8.8)** | **+7.8 (+4.9 to +11.0)** | -0.7 (-5.2 to +3.4) |

Paired bootstrap over questions, 10,000 resamples; `uv run python -m
lab.agents.compare ircot_hybrid react_hybrid single_rag` prints this table.

1. **IRCoT clearly beats one search on bridge questions and does not clearly beat
   ReAct.** The +1.9 over ReAct is within the noise. With BM25 the two are even:
   +0.1 (-2.9 to +3.0).
2. **It finds more, and that explains little of the gain.** It misses a gold
   paragraph on 9 questions; ReAct on 38 and SingleRAG on 65. But on the 258
   questions where both IRCoT and ReAct saw every gold paragraph, F1 is still 0.787
   vs 0.769, about the same gap as overall. IRCoT's answers are also shorter, since
   ReAct's wordy answers lose points: on "To which taxonomic category do both
   Hyacinthoides and Anthriscus belong?" ReAct said "Angiosperms (flowering plants)"
   and IRCoT "genus".
3. **More paragraphs cost time and money, not accuracy.** IRCoT uses 3.9 LLM calls
   per question (ReAct 2.4) and 8,462 input tokens (ReAct 2,839), and takes 4.8 s
   against 2.9. Prefix caching keeps the bill at $0.26 for 300 questions. It stops
   early too: 89% of questions get 2 or 3 searches, 8 steps are almost never needed.
4. **Its stopping is not smarter than ReAct's.** On "What wrestling team is Mathew
   Thomas Rehwoldt a part of?", ReAct followed up on Aiden English and got The
   Vaudevillains. IRCoT read that he is on the SmackDown brand and wrote "So the
   answer is: SmackDown" right away, with the gold paragraphs already in front of it.
5. **The separate reader adds nothing here.** The answer the reasoning reaches by
   itself scores about the same as the reader's: F1 0.779 vs 0.778 with hybrid (reader
   minus reasoning -0.1, range -2.0 to +1.7), and 0.780 vs 0.768 with BM25 (-1.2, range
   -3.1 to +0.5). They differ on about 35 of 300 questions. The paper always uses a
   reader; dropping it would save one call per question.
6. **The gain is smaller than the paper's**, as expected: its up to 15-point answer
   gains came with BM25 over all of Wikipedia, while here one search already finds
   0.888 of the gold paragraphs. This corpus can't separate IRCoT from ReAct.

## Limits

- One LLM, one seed, 300 questions; differences under about 4 points overall, or
  about 8 on comparison questions alone, can be noise. We compared many pairs here
  without correcting for that.
- The corpus is small (2,957 paragraphs), so search is easy. Pooling all dev
  questions' paragraphs (~66k) would make search, and the agent's job, harder.
- The traces record little of ReAct's reasoning: with tools on, it mostly calls them
  without writing a thought.
- Traces save each reply's stop reason only from the SingleRAG variants on (older
  cached replies have none). No IRCoT or SingleRAG-variant reply was cut off. Of the 2,056
  older replies, one reached the 512-token limit, in closed-book.

## Next

The 66k-paragraph corpus, where search gets hard and IRCoT and ReAct should pull
apart; a prompt that asks for a short answer more firmly; then phase 3 reruns E2
and E4 on local Qwen.

Reproduce: `for c in bm25 dense hybrid; do uv run lab search configs/search/hotpot_$c.yaml; done`,
then `uv run --env-file .env lab agent configs/agents/<run>.yaml --workers 6`.
Scores: `results/agents/scores.csv` (10-question trial runs: `trials.csv`); every step
of every question: `results/agents/traces/<run>.jsonl`.
