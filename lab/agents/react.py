"""ReAct (Yao et al., ICLR 2023) with native tool calls.

The LLM sees the question and two tools, search(query) and finish(answer). Each
turn it either searches (our code runs Searcher.search and sends back the top
paragraphs) or finishes. The model, not our code, decides what to search next.

    turn 1   search("Inception director")         -> paragraphs: ... Christopher Nolan ...
    turn 2   search("Christopher Nolan birthplace") -> paragraphs: ... born in London ...
    turn 3   finish("London")

Guards: at most `max_steps` turns, then one last call without tools ("answer
now"); unparseable tool arguments or an unknown tool go back to the model as
an error message; a reply with text and no tool call counts as the answer.
"""

from __future__ import annotations

import json

from lab.agents import prompts
from lab.agents.baselines import parse_answer
from lab.agents.interface import Agent, Recorder
from lab.agents.tools import FINISH_SPEC, SEARCH_SPEC, format_docs

TOOLS = [SEARCH_SPEC, FINISH_SPEC]


class ReActAgent(Agent):
    needs_search = True

    def __init__(self, llm, tool=None, data=None, max_steps: int = 6, top_k: int = 5):
        super().__init__(llm, tool, data)
        self.max_steps, self.top_k = max_steps, top_k

    def answer(self, qid, question):
        rec = Recorder(qid, question)
        messages = [
            {"role": "system", "content": prompts.react_system(self.top_k, self.max_steps)},
            {"role": "user", "content": f"Question: {question}"},
        ]
        for _ in range(self.max_steps):
            reply = rec.llm(self.llm.chat(messages, tools=TOOLS))
            thought = reply.text or ""
            if not reply.tool_calls:
                # Some models answer in plain text instead of calling finish.
                rec.step("answer", thought)
                return rec.finish(parse_answer(thought))
            messages.append(reply.as_message())
            for call in reply.tool_calls:
                try:
                    args = json.loads(call.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except (json.JSONDecodeError, ValueError) as e:
                    msg = f"Error: could not parse the arguments of {call.name}: {e}. Send valid JSON."
                    rec.step("error", msg)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": msg})
                    continue
                if call.name == "finish":
                    rec.step("answer", thought)
                    return rec.finish(str(args.get("answer", "")))
                if call.name == "search" and str(args.get("query", "")).strip():
                    query = str(args["query"])
                    docs, seconds = self.tool.timed(query, self.top_k)
                    rec.search(query, [d.doc_id for d in docs], thought, seconds)
                    content = format_docs(docs)
                else:
                    content = (f"Error: unknown tool {call.name!r} or empty query. "
                               "Use search(query) or finish(answer).")
                    rec.step("error", content)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                thought = ""  # the thought belongs to the first call of this turn
        # Out of turns: one last call that must answer in text.
        messages.append({"role": "user", "content": prompts.FORCE_ANSWER})
        reply = rec.llm(self.llm.chat(messages, tools=TOOLS, tool_choice="none"))
        rec.step("forced_answer", reply.text or "")
        return rec.finish(parse_answer(reply.text), stop_reason="step_limit")
