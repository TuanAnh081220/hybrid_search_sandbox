"""The three reference points, one LLM call each. They differ only in what
goes into the prompt:

  ClosedBook  the question only: what the LLM knows from memory
  SingleRAG   the question + one search with the question, top k paragraphs
  Oracle      the question + the 2 gold paragraphs: the ceiling if search were perfect
"""

from __future__ import annotations

import random
import re

from lab.agents import prompts
from lab.agents.interface import Agent, Recorder, Trace
from lab.agents.tools import format_docs

_ANSWER = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)


def parse_answer(text: str | None) -> str:
    """The text after the last 'Answer:', else the last non-empty line."""
    text = (text or "").strip()
    found = _ANSWER.findall(text)
    out = found[-1] if found else (text.splitlines()[-1] if text else "")
    out = out.strip().strip("*").strip()
    return out.rstrip(".").strip().strip('"').strip()


def _ask(agent: Agent, rec: Recorder, prompt: str) -> Trace:
    reply = rec.llm(agent.llm.chat([{"role": "user", "content": prompt}]))
    rec.step("answer", reply.text or "")
    return rec.finish(parse_answer(reply.text))


class ClosedBook(Agent):
    def answer(self, qid, question):
        return _ask(self, Recorder(qid, question), prompts.closed_book(question))


class SingleRAG(Agent):
    needs_search = True

    def __init__(self, llm, tool=None, data=None, top_k: int = 5):
        super().__init__(llm, tool, data)
        self.top_k = top_k

    def answer(self, qid, question):
        rec = Recorder(qid, question)
        docs, seconds = self.tool.timed(question, self.top_k)
        rec.search(question, [d.doc_id for d in docs], seconds=seconds)
        return _ask(self, rec, prompts.read_paragraphs(question, format_docs(docs)))


class Oracle(Agent):
    """Skips search: the gold paragraphs from the dataset's labels, in a shuffled
    order (seeded by the question id) so their order gives nothing away."""

    def answer(self, qid, question):
        rec = Recorder(qid, question)
        ids = sorted(self.data.labels[qid])
        random.Random(qid).shuffle(ids)
        docs = self.tool.docs(ids)
        rec.saw(ids)
        return _ask(self, rec, prompts.read_paragraphs(question, format_docs(docs)))
