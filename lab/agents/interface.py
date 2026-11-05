"""What an agent returns: a Trace of every step, so we can score it and read it."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from lab.llm.interface import LLM, LLMReply


@dataclass
class Step:
    kind: str                       # "search" | "thought" | "answer" | "error" | "forced_answer"
    text: str = ""                  # what the model wrote, or the error message
    query: str | None = None
    doc_ids: list[str] = field(default_factory=list)


@dataclass
class Trace:
    qid: str
    question: str
    prediction: str = ""
    steps: list[Step] = field(default_factory=list)
    seen_doc_ids: list[str] = field(default_factory=list)  # every paragraph shown to the model
    n_searches: int = 0
    n_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0            # LLM reply times (original ones, even from the disk cache) + search times
    wall_seconds: float = 0.0       # clock time of this run: near 0 when replies come from the disk cache
    finish_reasons: list[str] = field(default_factory=list)  # one per LLM reply; "length" = cut off
    model: str = ""                 # as the API reports it
    date: str = ""
    stop_reason: str = ""           # "answered" | "step_limit" | "no_reasoning" | "error"
    cot_answer: str = ""            # IRCoT: the answer its reasoning reached ("" if none)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        d = dict(d)
        d["steps"] = [Step(**s) for s in d.get("steps", [])]
        return cls(**d)


class Recorder:
    """Builds a Trace while an agent works: counts calls, tokens, searches, seconds.

    Seconds add up the work itself, so a question costs the same whether its
    replies came from the API or from the disk cache (a hit keeps the original
    `reply.seconds`). Wall-clock time is kept next to it.
    """

    def __init__(self, qid: str, question: str):
        self.trace = Trace(qid, question, date=date.today().isoformat())
        self._t0 = time.perf_counter()

    def llm(self, reply: LLMReply) -> LLMReply:
        t = self.trace
        t.n_llm_calls += 1
        t.prompt_tokens += reply.prompt_tokens
        t.completion_tokens += reply.completion_tokens
        t.cached_tokens += reply.cached_tokens
        t.seconds += reply.seconds
        t.finish_reasons.append(reply.finish_reason)
        t.model = reply.model or t.model
        return reply

    def search(self, query: str, doc_ids: list[str], thought: str = "", seconds: float = 0.0) -> None:
        self.trace.n_searches += 1
        self.trace.seconds += seconds
        self.trace.steps.append(Step("search", thought, query, list(doc_ids)))
        self.saw(doc_ids)

    def saw(self, doc_ids: list[str]) -> None:
        seen = self.trace.seen_doc_ids
        seen.extend(d for d in doc_ids if d not in seen)

    def step(self, kind: str, text: str = "") -> None:
        self.trace.steps.append(Step(kind, text))

    def finish(self, prediction: str, stop_reason: str = "answered") -> Trace:
        self.trace.prediction = prediction.strip()
        self.trace.stop_reason = stop_reason
        self.trace.seconds = round(self.trace.seconds, 3)
        self.trace.wall_seconds = round(time.perf_counter() - self._t0, 3)
        return self.trace


class Agent(ABC):
    """Answers one question. Every agent gets the same three things; it uses what it needs."""

    needs_search = False  # True: the runner builds and indexes a searcher for it

    def __init__(self, llm: LLM, tool=None, data=None, **settings):
        self.llm, self.tool, self.data = llm, tool, data

    @abstractmethod
    def answer(self, qid: str, question: str) -> Trace: ...
