"""Where everything is written. All outputs live under results/:

  results/scores.csv         one row per (dataset, experiment): the headline numbers
  results/retrieved/         what each experiment returned: for every query, the
                             top docs in order (a "ranking"; papers call it a run file)
  results/tuning/            every setting tried while tuning one knob (e.g. fusion alpha)
  results/plots/             figures used by the reports
  results/agents/            phase 2: scores.csv (answer scores, one row per full run),
                             trials.csv (the same for `--limit` trial runs) and
                             traces/<run>.jsonl (every step of every question)
  cache/                     doc embeddings and LLM replies, rebuilt on demand (not a result)
"""

from pathlib import Path

RESULTS = Path("results")
SCORES_CSV = RESULTS / "scores.csv"
RETRIEVED = RESULTS / "retrieved"
TUNING = RESULTS / "tuning"
PLOTS = RESULTS / "plots"
CACHE = Path("cache")

AGENT_RESULTS = RESULTS / "agents"
AGENT_SCORES_CSV = AGENT_RESULTS / "scores.csv"
AGENT_TRIALS_CSV = AGENT_RESULTS / "trials.csv"
TRACES = AGENT_RESULTS / "traces"
LLM_CACHE = CACHE / "llm"
