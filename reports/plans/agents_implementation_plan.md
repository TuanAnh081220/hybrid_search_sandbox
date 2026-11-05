# Phase 2 agents: implementation plan

Nov 5, 2026. Research background: `agents_plan.md`. Live version: https://claude.ai/artifact/DFv3y3CFpZ3WsXbsXxHh3w

Phase 2 adds one command, `uv run lab agent <config>`. It answers 300 HotpotQA questions with DeepSeek's `deepseek-flash` model (thinking off) in five ways and scores the answers. Phase 1 search stays as it is.

## What changes in the repo

- **New `lab/llm/`:** the LLM client (OpenAI-compatible; DeepSeek now, our own Ollama or vLLM server later through the same code). Every reply is cached on disk, so a rerun is free.
- **New `lab/agents/`:** the four agents (closed-book, SingleRAG, Oracle, ReAct) and answer scoring (exact match, F1, gold-paragraph recall).
- **New HotpotQA loader** in `lab/common/datasets/hotpotqa.py`: 300 dev questions (fixed seed) and their ~3k paragraphs, in the same `BeirData` shape plus answers and question types.
- **New folders:** `configs/agents/` and `configs/llm/` for configs, `results/agents/` for outputs (scores.csv and traces/, both committed).
- **Small edits to phase 1:** `lab search` learns to load HotpotQA and to report Recall@5 and @10; `Searcher` gets an `index(corpus)` helper. Nothing else in search changes.
- **Setup:** the `openai` package goes in `pyproject.toml`. `.env` is already in `.gitignore` (commit 55ac1e0).
- `lab/inference/` stays for phase 3 only (serving configs, benchmarks).

## Build order

| # | Milestone | Done when |
| --- | --- | --- |
| M0 | Prep: `uv add openai`, paths, `Searcher.index()` | tests still green |
| M1 | HotpotQA loader, E0 retrieval recall (no LLM, no key) | E0 rows in results/scores.csv |
| M2 | `lab/llm`: client, disk cache, scripted fake for tests | one real call, second call is a cache hit |
| M3 | Answer scoring, runner, `lab agent`, closed-book | E1 row |
| M4 | Search tool, SingleRAG, Oracle | E2, E3 rows |
| M5 | ReAct (search + finish tools, max 6 steps) | 10-question trial read by eye, then E4, E5 |
| M6 | `reports/06_agents.md` | committed |

Tests use a scripted fake LLM, never the network: EM/F1 on HotpotQA's own examples; the ReAct loop finishing, hitting the step limit, getting malformed tool arguments, and replying with text only; Oracle seeing exactly the gold paragraphs; the cache hitting and never storing the key.

## What you can expect

| Run | What it is | Time | Cost (peak, no cache hits) |
| --- | --- | --- | --- |
| E0 | One search per question, no LLM: does it find both gold paragraphs? | 5 min | free |
| E1 | Closed-book: DeepSeek answers from memory | 5 min | about $0.10 |
| E2 | SingleRAG: one search, then answer | 5 min | about $0.15 |
| E3 | Oracle: given the 2 gold paragraphs (the ceiling) | 5 min | about $0.05 |
| E4 | ReAct with hybrid search, up to 6 searches | 15 to 30 min | $0.50 to $1.10 |
| E5 | ReAct with BM25-only search | 15 to 30 min | $0.50 to $1.10 |

**Model and cost.** `deepseek-flash` (DeepSeek-V4.1-Flash-1017), thinking off via `extra_body={"thinking": {"type": "disabled"}}`. `deepseek-chat` is a legacy name scheduled for discontinuation on 2026-07-24. Prices per 1M tokens, checked Nov 5 on https://api-docs.deepseek.com/quick_start/pricing:

| | Input, cache hit | Input, cache miss | Output |
| --- | --- | --- | --- |
| Peak (01:00–04:00 and 06:00–10:00 UTC, weekdays) | $0.006 | $0.30 | $1.20 |
| Off-peak (all other hours and weekends) | $0.003 | $0.15 | $0.60 |

All of E1 to E5: under $3 at peak, under $1.50 off-peak. In Toronto time, peak is about 8–11 pm and 1–5 am.

Each run writes a row to `results/agents/scores.csv` (EM, F1, gold-paragraph recall, searches, tokens, seconds and cost per question, split by bridge and comparison) and a trace file `results/agents/traces/<run>.jsonl` (every step of every question, doc ids only).

Expected order on F1: closed-book < SingleRAG < ReAct ≤ Oracle, with ReAct's gain mostly on bridge questions. DeepSeek knows a lot of Wikipedia, so closed-book may score high. If ReAct does not beat SingleRAG, the traces show why.

About 10 hours of coding plus 1.5 hours of runs. Cut line: if ReAct has not started by 4 pm, run only E4 and leave E5 and E3 for Friday.

## Prepared (Nov 5)

- [x] `DEEPSEEK_API_KEY` set; `.env` ignored by git
- [x] DeepSeek balance topped up
- [x] Prices checked (above)
- [x] `hotpotqa/hotpot_qa` downloads on the Mac: 7,405 dev questions, ~47 s, ~920 MB in ~/.cache/huggingface
- [x] Decisions: start with the ~3k-paragraph corpus (switch to ~66k pooled if E0 shows search is too easy); commit trace files

## After Thursday

Done Nov 5, on branch `phase2-ircot` (results in `reports/06_agents.md`):

- **Timing fix:** a trace's `seconds` now adds up LLM reply times and search times, so replies from the disk cache count. Clock time is kept in `wall_seconds`. Traces also save each reply's `finish_reasons`.
- **New files:** `lab/agents/ircot.py`, `lab/agents/compare.py` (paired bootstrap of two runs), `configs/agents/single_rag_bm25.yaml`, `single_rag_dense.yaml`, `ircot_hybrid.yaml`, `ircot_bm25.yaml`, `results/agents/trials.csv` (`--limit` runs no longer go in `scores.csv`).

| Run | What it is | Cost (peak, upper bound) |
| --- | --- | --- |
| SingleRAG, BM25 and dense | One search with a weaker and a stronger search | $0.14 |
| E6 | IRCoT with hybrid search | $0.26 |
| E7 | IRCoT with BM25 | $0.25 |

Next: the 66k-paragraph corpus, then optional Self-Ask, a HyDE query rewriter and an LLM reranker (RankGPT). Phase 3 reruns E2 and E4 on local Qwen by changing only `configs/llm/`.
