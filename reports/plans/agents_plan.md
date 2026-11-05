# Plan: the search agent (ReAct on HotpotQA)

**In short:** on Thursday, build an LLM that answers two-step questions ("Which country was the director of film X born in?") by calling our hybrid search as a tool, several times if needed. That is a **ReAct** agent. We compare it with three simple reference points: the LLM answering from memory, the LLM given one search's results, and the LLM given the two right paragraphs (the best case). Data: 300 HotpotQA questions and their paragraphs (about 3k), which our phase 1 code can search unchanged. LLM: **DeepSeek through its API** (`deepseek-flash`, thinking off), chosen Nov 4 (section 6), behind an OpenAI-style client, so local Qwen or vLLM later is only a different address and model name. The API key stays in an environment variable, never in the repo (section 5). IRCoT, a fixed retrieve-then-think loop, follows after Thursday as the agent to beat. No code yet; questions are at the end.

## 1. Where we are

The project has three phases, one module each, built in order: **phase 1, hybrid search** (`lab/search`, this week); **phase 2, agents** (`lab/agents`, this plan), which uses an LLM through an API; **phase 3, LLM inference** (`lab/inference`), where we run the model ourselves: local Qwen via Ollama, then vLLM serving. Calling an API is not inference work, so phase 2 only needs a thin client; phase 3 later swaps in our own served model with a config change.


- `Searcher.search(query, top_k)` already returns ranked hits and was designed to be "the agent's tool". Best setup: hybrid convex (α 0.5), about 20 ms per query.
- `lab/agents/` and `lab/inference/` are empty placeholders. The LLM client goes in a new `lab/llm/` (decided Nov 5); `lab/inference/` keeps only phase 3 serving and benchmarks.
- Wednesday's reranking work adds the **doc-text lookup** (id to text). The agent needs it too: it must *read* the paragraphs, not just get ids.
- One correction to the outline: `BeIR/hotpotqa` has the questions and which paragraphs are relevant, but **not the answers**, and its corpus is 5.2M paragraphs. For answer scoring we need the original HotpotQA release (section 4).

## 2. The idea in plain words

Phase 1 answers "which documents are relevant?". The agent answers the question itself, and some questions need two lookups: to answer "where was the director of *Inception* born?" you first find the director, then search for that person. One search with the whole question often finds only the first half.

An **agent** is an LLM in a loop. Each turn it either calls a tool (here: `search("...")`, which returns the top 5 paragraphs) or gives its final answer. It reads what came back and decides the next search itself. The cost: several LLM calls per question instead of one, so it is slower and pricier, and a small LLM can get lost (repeat the same search, never finish). The experiment asks whether the extra searching pays for itself.

## 3. Short literature review: the options

| Method | How it works, simply | Needs | Fit for this project |
|---|---|---|---|
| **ReAct**, [Yao et al., ICLR 2023](https://arxiv.org/abs/2210.03629) | The LLM alternates "thought, action (search or finish), observation" until it answers. It decides when and what to search. | An LLM that follows a format or supports tool calls | **Yes, Thursday.** The standard agent baseline, already in the outline |
| **Self-Ask**, [Press et al., 2022](https://arxiv.org/abs/2210.03350) | The LLM writes explicit follow-up questions ("Who directed Inception?"), searches each one, then answers the original. | Same as ReAct, simpler prompt | Optional. Close to ReAct with a stricter shape; a cheap extra prompt if time allows |
| **IRCoT**, [Trivedi et al., ACL 2023](https://arxiv.org/abs/2212.10509) | A fixed loop run by our code: search with the question, let the LLM write one reasoning sentence, search with that sentence, add the new paragraphs, repeat (about 3 to 5 rounds), then answer. | No tool calling at all; works with small models | **After Thursday**, as in the outline. Reported big gains in finding the right paragraphs on HotpotQA. The fair rival to ReAct: same LLM, but the code, not the LLM, drives the searching |
| **Self-RAG**, [Asai et al., ICLR 2024](https://arxiv.org/abs/2310.11511) | A model *trained* to emit special tokens: "retrieve now?", "is this paragraph relevant?", "is my answer supported?" | Their fine-tuned model weights | **No.** Our scope has no training, and imitating it with prompts is no longer Self-RAG. Worth citing as the "learned" end of the spectrum |
| **Query rewriting**: HyDE ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)), Rewrite-Retrieve-Read ([Ma et al., 2023](https://arxiv.org/abs/2305.14283)) | Before searching, the LLM rewrites the question (HyDE: writes a fake answer paragraph and searches with that) | One extra LLM call per query | Later in phase 2, already in the outline as a stage before retrieval. Easy to test on SciFact and NFCorpus too, scored with our existing nDCG |
| **Question decomposition**: least-to-most prompting ([Zhou et al., 2022](https://arxiv.org/abs/2205.10625)) | Split the question into sub-questions up front, answer them in order | One planning call | Covered in practice by Self-Ask; no separate run |
| Newer: RL-trained search agents (e.g. Search-R1, 2025) | Train the model with reinforcement learning to search well | Training and a GPU | Out of scope; mention as where the field is going |

What the papers tell us that matters here (from memory, check before quoting):

1. **Multi-step beats one search on two-step questions**, but the margin depends on the LLM. In ReAct's own HotpotQA results, ReAct alone was not clearly better than reasoning without search (exact match around 27 to 35 with a 540B model); it won mostly when combined with other tricks. With small models, getting the format right is the main failure.
2. **IRCoT's lesson: the searching can be scripted.** Letting the code decide when to search, and only asking the LLM for one sentence at a time, worked well even with small models. That makes it a strong comparison for ReAct.
3. **Strong LLMs already know a lot of Wikipedia.** HotpotQA is built from Wikipedia, so a big model can answer many questions from memory. The closed-book run tells us how much search really adds.

**Recommendation:** ReAct plus three reference runs on Thursday (closed-book, one-search RAG, gold paragraphs). IRCoT next, then Self-Ask as an optional prompt variant. Skip Self-RAG. Keep query rewriting (HyDE) as the phase 2 stage the outline already plans.

## 4. Data: a HotpotQA mini-corpus

- **Source:** the original HotpotQA, "distractor" setting, dev split (`hotpotqa/hotpot_qa`, config `distractor`, on the Hugging Face hub). Each question comes with its answer, its 2 gold paragraphs and 8 look-alike distractor paragraphs, and a type: *bridge* (find A, then use A to find B; about 80%) or *comparison* ("which is older, X or Y?").
- **Sample:** 300 questions with a fixed seed. Their 10 paragraphs each, pooled, make a corpus of about 3k paragraphs, all on similar topics, so it is not trivially easy. If that proves too easy, a harder option is pooling the paragraphs of all ~7.4k dev questions (about 66k paragraphs, roughly 15 minutes to encode on the M1).
- **Fits phase 1 as-is:** a loader `lab/common/datasets/hotpotqa.py` returns the same `BeirData` (corpus, queries, labels = the 2 gold paragraphs) plus an `answers` dict. So `lab search` on HotpotQA gives Recall@k for free: how often does one search find both gold paragraphs? That number explains much of the agent result.

## 5. What we will build (Thursday)

1. **LLM client, `lab/llm/`.** One small interface: `chat(messages, tools) -> reply (text or tool calls, tokens used, seconds)`. One backend for now:
   - `OpenAICompatLLM`: talks to any server with the OpenAI-style API, using the `openai` Python package. DeepSeek's API is one of these (address `https://api.deepseek.com`), and so are Ollama and vLLM, so switching later is a config change, not new code.
   Every reply is **cached on disk**, keyed by the exact request, and runs use temperature 0. Re-scoring or re-running a crashed job is then free and repeatable, and a rerun costs nothing. Each trace also records the date and the model id the API reports, because DeepSeek can update the model behind the name `deepseek-flash` without notice. Rate-limit and network errors are retried with a growing wait. Picked by `type:` in a config, like search components.

   Example config block (the key itself never appears in it):
   ```yaml
   llm:
     type: openai-compatible
     base_url: https://api.deepseek.com
     model: deepseek-flash          # thinking off: extra_body thinking.type=disabled
     api_key_env: DEEPSEEK_API_KEY   # name of the environment variable, not the key
     temperature: 0
   ```
2. **Agents, `lab/agents/`.** `Agent.answer(question) -> trace` (final answer, every step, every paragraph seen, tokens, seconds).
   - `ClosedBook`: no search.
   - `SingleRAG`: one search with the question, top 5 paragraphs into the prompt, answer.
   - `Oracle`: the 2 gold paragraphs in the prompt (the ceiling: "if search were perfect").
   - `ReActAgent`: native tool calling with two tools, `search(query)` (top 5 paragraphs, title + text) and `finish(answer)`; at most 6 steps; if it runs out, it must answer with what it has. All agents ask for a short answer ("a name, date or yes/no, no sentence"), because exact match punishes extra words.
3. **Answer scoring, `lab/agents/evaluate.py`.**
   - **Exact match (EM)** and **F1** (word overlap), using HotpotQA's standard cleanup (lowercase, drop punctuation and "a/an/the").
   - **Gold paragraph recall:** did the agent ever see both gold paragraphs? Separates "search failed" from "reading failed".
   - Searches per question, tokens per question, seconds per question.
   Headline rows go to `results/agents/scores.csv`, full traces to `results/agents/traces/<run>.jsonl`, so we can read examples of success and failure.
4. **Config and command:** `configs/agents/react.yaml` names the dataset sample, the search config (reuses `configs/search/hybrid_convex.yaml`), the LLM and the agent settings. `uv run lab agent configs/agents/react.yaml`.
5. **Keeping the key safe.** The code reads the key from the environment variable named in the config and stops with a clear message if it is missing. Two ways to set it, both outside git:
   - In your shell profile: `export DEEPSEEK_API_KEY=...` in `~/.zshrc`.
   - Or a `.env` file in the repo root holding `DEEPSEEK_API_KEY=...`, run with `uv run --env-file .env lab agent ...`. First add `.env` to `.gitignore` (it is not there today), so the file can never be committed.

   The key never goes into configs, results, traces, logs or chat messages. If it ever leaks, delete it on DeepSeek's site and make a new one. A spending limit (top up a small balance, for example $5) caps the damage of a bug that loops.
6. **Tests:** EM/F1 on HotpotQA's own examples; the ReAct loop with a fake LLM that replies from a script (finishes, hits the step limit, handles a malformed tool call); `Oracle` sees exactly the gold paragraphs.

**Running it:** try 10 questions first to check the speed, the cost and that tool calls parse. Then send a few questions at a time in parallel (about 4 to 8), so each 300-question run takes roughly 10 to 30 minutes. **If Thursday runs short,** cut in this order: the BM25-tool run (E5), then the `Oracle` row. ReAct, SingleRAG and closed-book stay.

## 6. Open decision: which LLM?

| | DeepSeek API, `deepseek-flash` (chosen; was `deepseek-chat`) | Ollama + Qwen2.5-7B on your Mac | Claude API (Haiku 5.5, or Sonnet 5.5) | vLLM + Qwen2.5-7B |
|---|---|---|---|---|
| Setup | Your existing key; `openai` package | Install Ollama, download about 5 GB | API key, `anthropic` package | Needs an NVIDIA GPU with 24 GB; does not run on the M1 |
| Speed (rough guess) | About 10 to 20 s per ReAct question, several in parallel: 300 questions in about 10 to 30 minutes. Speed can drop at busy times | 30 to 60 s per ReAct question, one at a time: 300 questions take about 3 to 5 hours | A few seconds per question, in parallel: about 10 minutes | Fast, many in parallel |
| Money | Cheap. Checked Nov 5 on the pricing page: $0.30 per million input tokens ($0.006 when the start of a prompt repeats) and $1.20 per million output at peak hours, half that off-peak. All Thursday runs: a few dollars at most | Free | Haiku 5.5: well under $1 for everything. Sonnet 5.5: roughly $5 to $15 | GPU rental, a few dollars per hour |
| Quality as an agent | Strong, supports native tool calls | Weakest: 7B models often break the tool format or loop | Strong, reliable tool use | Same model as Ollama |
| Knows answers from memory? | A lot (a very large model), so closed-book will score high and the gain from search will look smaller | Less, so the agent's effect is clearer | A lot | Less |
| Learning value | Open-weights model behind an API, same client code as vLLM | Open model, local, same weights vLLM will serve later | Best "what a good agent can do" reference | The phase 3 inference study (prefix caching, latency) |
| Data leaves your machine | Yes, to DeepSeek's servers (public Wikipedia text, so low concern) | No | Yes | Depends on where the GPU is |

**Decided Nov 4: DeepSeek API for now; model updated Nov 5 to `deepseek-flash` with thinking off, because `deepseek-chat` is a legacy name scheduled for discontinuation on 2026-07-24** (this replaces the Nov 3 choice of local Qwen2.5-7B). It is fast enough to go **back to all 300 questions**, costs a few dollars at most, and uses the same OpenAI-style client as Ollama and vLLM. Keep thinking off: the reasoning model writes long hidden reasoning on every step, so it is slower and costlier, and plain chat is the usual ReAct setting. Because a large model already knows much of Wikipedia, the closed-book row (E1) matters more: it shows how much of each score comes from memory rather than search. Local Qwen stays possible later with the same code.

## 7. Experiments (Block E)

| Run | What | LLM | Questions |
|---|---|---|---|
| E0 | Retrieval only: `lab search` on the mini-corpus (BM25, dense, hybrid), Recall@5 / @10 of gold paragraphs | none | 300 |
| E1 | Closed-book | DeepSeek | 300 |
| E2 | SingleRAG, hybrid, top 5 | DeepSeek | 300 |
| E3 | Oracle, gold paragraphs | DeepSeek | 300 |
| E4 | ReAct, hybrid tool, top 5, max 6 steps | DeepSeek | 300 |
| E5 | ReAct with a BM25-only tool | DeepSeek | 300 |

Rough time (guesses until the 10-question trial): E1 to E3 a few minutes each, E4 and E5 about 10 to 30 minutes each. Rough cost: a few dollars for all five.

E5 links the two phases: does better search give better answers, or does an agent make up for weaker search by searching more?

Each row reports EM, F1, gold paragraph recall, searches per question, tokens and seconds per question, split by bridge and comparison questions.

**How we will know it worked:** the order should be closed-book < SingleRAG < ReAct ≤ Oracle on F1, with ReAct's gain concentrated on bridge questions. If ReAct does *not* beat SingleRAG, that is a real finding (papers saw the same with smaller models), and the traces will show why: format errors, repeated searches, or giving up early.

**Write-up:** `reports/06_agents.md`, same style as the fusion report, with 3 to 5 example traces.

## 8. Open questions for you

1. ~~Which LLM?~~ Decided Nov 4: DeepSeek API (`deepseek-flash` since Nov 5), replacing the Nov 3 choice of local Qwen2.5-7B.
2. ~~Keep a local Qwen2.5-7B comparison for later?~~ Decided Nov 4: yes, as its own step in the LLMs module after Thursday (rerun E2 and E4 on 100 questions with Qwen via Ollama), before vLLM. See the outline's "After Thursday, by module".
3. ~~Mini-corpus size?~~ Decided Nov 5: start with the 300 questions' own ~3k paragraphs; switch to the ~66k pooled dev paragraphs only if E0 shows search is too easy. Trace files are committed (doc ids only, a few MB per run).
4. ~~IRCoT order after Thursday?~~ Settled by the phase order: IRCoT is phase 2 on DeepSeek; vLLM is phase 3.
