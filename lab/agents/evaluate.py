"""Answer scoring for HotpotQA, following the official evaluation script.

  EM            exact match after normalization (lowercase, no punctuation,
                no a/an/the, single spaces)
  F1            word overlap between prediction and gold; yes/no/noanswer must
                match exactly
  lenient       1 if one normalized answer contains the other ("Bartók" vs
                "Béla Viktor János Bartók"); yes/no must still match exactly.
                HotpotQA golds are sometimes a full name or a whole sentence,
                which EM and F1 punish. Not an official metric: report it next
                to EM and F1, never instead of them.
  gold recall   share of the 2 gold paragraphs the agent ever saw (0, 0.5, 1):
                separates "search failed" from "reading failed"
"""

from __future__ import annotations

import re
import statistics
import string
from collections import Counter
from pathlib import Path

import pandas as pd

from lab.agents.interface import Trace
from lab.common.paths import AGENT_SCORES_CSV


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pt), common / len(gt)
    return 2 * precision * recall / (precision + recall)


def lenient_match(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if not p:
        return 0.0
    if p in {"yes", "no"} or g in {"yes", "no"}:
        return float(p == g)
    return float(f" {p} " in f" {g} " or f" {g} " in f" {p} ")


def gold_recall(trace: Trace, gold_ids) -> float:
    gold = set(gold_ids)
    return len(gold & set(trace.seen_doc_ids)) / len(gold) if gold else 0.0


def cost_usd(trace: Trace, prices: dict | None) -> float:
    if not prices:
        return 0.0
    uncached = trace.prompt_tokens - trace.cached_tokens
    return (uncached * prices.get("input", 0) + trace.cached_tokens * prices.get("cached_input", 0)
            + trace.completion_tokens * prices.get("output", 0)) / 1e6


def per_question(trace: Trace, data) -> dict:
    gold = data.answers[trace.qid]
    return {"em": exact_match(trace.prediction, gold), "f1": f1(trace.prediction, gold),
            "lenient": lenient_match(trace.prediction, gold),
            "gold_recall": gold_recall(trace, data.labels[trace.qid]),
            "type": data.types[trace.qid]}


def summarize(traces: list[Trace], data, name: str, prices: dict | None = None) -> dict:
    rows = [per_question(t, data) for t in traces]
    mean = lambda xs: round(statistics.mean(xs), 4) if xs else None  # noqa: E731
    out = {"dataset": data.name, "name": name, "n": len(traces),
           "em": mean([r["em"] for r in rows]), "f1": mean([r["f1"] for r in rows]),
           "lenient": mean([r["lenient"] for r in rows]),
           "gold_recall": mean([r["gold_recall"] for r in rows])}
    for kind in ("bridge", "comparison"):
        sub = [r for r in rows if r["type"] == kind]
        out[f"em_{kind}"] = mean([r["em"] for r in sub])
        out[f"f1_{kind}"] = mean([r["f1"] for r in sub])
    out.update({
        "searches_per_q": mean([t.n_searches for t in traces]),
        "llm_calls_per_q": mean([t.n_llm_calls for t in traces]),
        "prompt_tokens_per_q": mean([t.prompt_tokens for t in traces]),
        "completion_tokens_per_q": mean([t.completion_tokens for t in traces]),
        "seconds_per_q": mean([t.seconds for t in traces]),
        "wall_seconds_per_q": mean([t.wall_seconds for t in traces]),
        "cost_per_q_usd": round(statistics.mean([cost_usd(t, prices) for t in traces]), 6) if traces else None,
        "cost_total_usd": round(sum(cost_usd(t, prices) for t in traces), 6),
        "step_limit_rate": mean([float(t.stop_reason == "step_limit") for t in traces]),
        "error_rate": mean([float(t.stop_reason == "error") for t in traces]),
        "model": ",".join(sorted({t.model for t in traces if t.model})),
    })
    return out


def save_agent_scores(row: dict, path: Path = AGENT_SCORES_CSV) -> pd.DataFrame:
    """Upsert one row keyed by (dataset, name)."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["dataset"] == row["dataset"]) & (old["name"] == row["name"]))]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = new.sort_values(["dataset", "f1"], ascending=[True, False])
    new.to_csv(path, index=False)
    return new
