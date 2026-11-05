"""One agent experiment: config -> traces -> scores (`lab agent <config>`).

Loads the questions, builds the LLM (with its disk cache) and, if the agent
searches, the phase 1 Searcher indexed on the corpus. Questions are answered
in parallel threads (LLM calls take seconds; search is behind a lock). Each
trace is appended to results/agents/traces/<run>.jsonl as soon as it is done,
so a stopped run resumes where it left off: questions already answered are
skipped, and any LLM call made before is served from the cache. Errors are
retried on the next run.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from lab.agents.evaluate import save_agent_scores, summarize
from lab.agents.interface import Recorder, Trace
from lab.agents.registry import AGENTS
from lab.agents.tools import SearchTool
from lab.common.datasets import load_data
from lab.common.paths import AGENT_TRIALS_CSV, TRACES
from lab.llm import build_llm, load_llm_config


def _load_yaml(x: dict | str) -> dict:
    return yaml.safe_load(Path(x).read_text()) if isinstance(x, (str, Path)) else dict(x)


def read_traces(path: Path) -> dict[str, Trace]:
    out: dict[str, Trace] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                t = Trace.from_dict(json.loads(line))
                out[t.qid] = t  # a later line for the same question wins
    return out


def write_traces(path: Path, traces: dict[str, Trace]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for qid in sorted(traces):
            f.write(json.dumps(traces[qid].to_dict(), ensure_ascii=False) + "\n")


def run_agent_experiment(cfg: dict[str, Any], limit: int | None = None, workers: int = 4,
                         rescore: bool = False) -> dict:
    name = cfg["name"] + (f"_n{limit}" if limit else "")
    data = load_data(cfg["dataset"])
    qids = sorted(data.queries)[:limit] if limit else sorted(data.queries)
    path = TRACES / f"{name}.jsonl"
    llm_cfg = load_llm_config(cfg["llm"])
    prices = llm_cfg.get("price_per_m")

    traces = read_traces(path)
    llm = None
    if not rescore:
        todo = [q for q in qids if q not in traces or traces[q].stop_reason == "error"]
        if todo:
            agent = _build_agent(cfg, llm_cfg, data)
            llm = agent.llm
            lock = threading.Lock()
            path.parent.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=workers) as pool, path.open("a") as f:
                futures = {pool.submit(_answer, agent, q, data.queries[q]): q for q in todo}
                for fut in tqdm(as_completed(futures), total=len(futures), desc=name):
                    t = fut.result()
                    with lock:
                        traces[t.qid] = t
                        f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
                        f.flush()
        write_traces(path, {q: traces[q] for q in sorted(traces)})

    done = [traces[q] for q in qids if q in traces]
    row = summarize(done, data, name, prices)
    # A --limit run is a trial: it must not sit among the full runs in scores.csv.
    if limit:
        save_agent_scores(row, AGENT_TRIALS_CSV)
    else:
        save_agent_scores(row)
    print(f"wrote {path} ({len(done)} questions)")
    if hasattr(llm, "misses"):
        print(f"LLM disk cache: {llm.hits} hits, {llm.misses} misses (real API calls)")
    print({k: row[k] for k in ("em", "f1", "gold_recall", "searches_per_q", "seconds_per_q",
                               "wall_seconds_per_q", "cost_total_usd", "step_limit_rate", "error_rate")})
    return row


def _build_agent(cfg, llm_cfg, data):
    agent_cfg = dict(cfg["agent"])
    cls = AGENTS.resolve(agent_cfg.pop("type"))
    searcher = None
    if cls.needs_search:
        from lab.search.searcher import build_searcher

        searcher = build_searcher(_load_yaml(cfg["search"]))
        searcher.index(data.corpus)
    tool = SearchTool(searcher, data.corpus, top_k=agent_cfg.get("top_k", 5))
    return cls(build_llm(llm_cfg), tool, data, **agent_cfg)


def _answer(agent, qid: str, question: str) -> Trace:
    try:
        return agent.answer(qid, question)
    except Exception as e:  # one bad question must not stop a 300-question run
        rec = Recorder(qid, question)
        rec.step("error", f"{type(e).__name__}: {e}")
        return rec.finish("", stop_reason="error")
