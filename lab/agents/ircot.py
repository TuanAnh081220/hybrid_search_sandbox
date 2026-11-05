"""IRCoT (Trivedi et al., ACL 2023, arXiv 2212.10509), sections 3.1 and 4.1.

Our code runs the loop; the LLM never calls a tool. It writes one reasoning
sentence at a time, and that sentence is the next search query:

    search(question)                -> 5 paragraphs
    step 1  "Lost Gravity was manufactured by Mack Rides."
            search(that sentence)   -> add the new ones (no duplicates)
    step 2  "So the answer is: Germany."   -> stop
    reader  a separate call answers from all collected paragraphs

Stops when a sentence contains "answer is:" or after `max_steps` steps; at most
`max_paragraphs` are collected (once full we stop searching and keep reasoning).
Only the first sentence of each reply is kept, as in the paper.

The reader's answer is the prediction. The answer the reasoning itself reached
is saved as `Trace.cot_answer`, so it can be scored for free.

One change from the paper: it used a completion model; we use the chat API, with
the demonstrations as example messages, one reasoning sentence per turn. Shown a
whole chain in one message, the model rewrites a whole chain every turn ("fact.
So the answer is: X."), and keeping the first sentence throws the answer away,
so it never stops. The reader uses the same prompt as SingleRAG, so a difference
between the two comes from the paragraphs.
`stop_reason` "step_limit" means the reasoning never said "answer is:"; the
reader still answers.
"""

from __future__ import annotations

import re

from lab.agents import prompts
from lab.agents.baselines import parse_answer
from lab.agents.interface import Agent, Recorder
from lab.agents.tools import format_docs
from lab.common.types import Doc

_ANSWER_IS = re.compile(r"answer is:\s*(.*)", re.IGNORECASE | re.DOTALL)
# Only periods and line ends: a reply is one plain sentence, and "!" or "?" are mostly
# inside titles ("Totally Spies! The Movie").
_SENTENCE_END = re.compile(r"\.[\"'”’)\]]*(?=\s)|\n")
# A period here does not end a sentence: "J. K. Rowling", "St. Louis", "U.S. Army".
_ABBREVIATION = re.compile(r"(?:\b[A-Z]|\b(?:St|Mt|Dr|Mr|Mrs|Ms|Jr|Sr|Inc|Ltd|Co|Gen|Col|Lt|Sgt|Rev|"
                           r"Prof|Sen|Gov|Pres|Op|vs|etc|e\.g|i\.e|ca))\.$")


def first_sentence(text: str | None) -> str:
    text = (text or "").strip()
    for m in _SENTENCE_END.finditer(text):
        head, rest = text[:m.end()], text[m.end():].lstrip()
        if not rest:
            break
        if m.group() != "\n":
            if _ABBREVIATION.search(head) or rest[0].islower():
                continue
            if head.endswith("No.") and rest[0].isdigit():  # "Hurricane No. 1"
                continue
        return head.strip()
    return text


def answer_in(sentence: str) -> str | None:
    """The answer in a sentence containing 'answer is:', else None."""
    m = _ANSWER_IS.search(sentence)
    if not m:
        return None
    return m.group(1).strip().strip("*").rstrip(".").strip().strip('"').strip()


class IRCoTAgent(Agent):
    needs_search = True

    def __init__(self, llm, tool=None, data=None, top_k: int = 5, max_steps: int = 8,
                 max_paragraphs: int = 15):
        super().__init__(llm, tool, data)
        self.top_k, self.max_steps, self.max_paragraphs = top_k, max_steps, max_paragraphs
        self.demos = _demo_messages()

    def _search(self, rec: Recorder, query: str, collected: list[Doc], thought: str = "") -> None:
        """Search and add what is new. Only the paragraphs kept count as seen by the model."""
        docs, seconds = self.tool.timed(query, self.top_k)
        have = {d.doc_id for d in collected}
        new = [d for d in docs if d.doc_id not in have][:self.max_paragraphs - len(collected)]
        collected.extend(new)
        rec.search(query, [d.doc_id for d in new], thought, seconds)

    def _next_sentence(self, rec: Recorder, question: str, collected: list[Doc], thoughts: list[str]) -> str:
        user = prompts.ircot_turn(format_docs(collected), question, " ".join(thoughts))
        reply = rec.llm(self.llm.chat(self.demos + [{"role": "user", "content": user}]))
        return first_sentence(reply.text)

    def answer(self, qid, question):
        rec = Recorder(qid, question)
        collected: list[Doc] = []
        thoughts: list[str] = []
        self._search(rec, question, collected)
        stop = "step_limit"
        for _ in range(self.max_steps):
            sentence = self._next_sentence(rec, question, collected, thoughts)
            if not sentence:
                rec.step("error", "empty reasoning sentence")
                stop = "no_reasoning"
                break
            thoughts.append(sentence)
            found = answer_in(sentence)
            if found is not None:
                rec.step("thought", sentence)
                rec.trace.cot_answer = found
                stop = "answered"
                break
            if len(collected) < self.max_paragraphs:
                self._search(rec, sentence, collected, sentence)
            else:
                rec.step("thought", sentence)
        reply = rec.llm(self.llm.chat([{"role": "user", "content":
                                        prompts.read_paragraphs(question, format_docs(collected))}]))
        rec.step("answer", reply.text or "")
        return rec.finish(parse_answer(reply.text), stop_reason=stop)


def _demo_messages() -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": prompts.IRCOT_SYSTEM}]
    for paragraphs, question, reasoning in prompts.IRCOT_DEMOS:
        docs = [Doc("", title, text) for title, text in paragraphs]
        user = prompts.ircot_turn(format_docs(docs), question)
        so_far = ""
        while so_far != reasoning:
            sentence = first_sentence(reasoning[len(so_far):])
            msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": sentence}]
            so_far = f"{so_far} {sentence}".strip()
            user = f"A: {so_far}"  # the paragraphs are not repeated, to keep the demonstrations short
    return msgs
