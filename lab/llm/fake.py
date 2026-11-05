"""A scripted LLM for tests: returns the replies it was given, in order, and
records every request. No network."""

from __future__ import annotations

import copy
from typing import Any, Callable

from lab.llm.interface import LLM, LLMReply, ToolCall

Script = LLMReply | Callable[[list[dict[str, Any]]], LLMReply] | Exception


class ScriptedLLM(LLM):
    def __init__(self, replies: list[Script]):
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, tool_choice="auto") -> LLMReply:
        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools,
                              "tool_choice": tool_choice})
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        reply = nxt(messages) if callable(nxt) else nxt
        return copy.deepcopy(reply)


def text(content: str, **kw) -> LLMReply:
    return LLMReply(text=content, prompt_tokens=kw.get("prompt_tokens", 10),
                    completion_tokens=kw.get("completion_tokens", 5), model="scripted")


def call(name: str, arguments: str, id: str = "call_1") -> LLMReply:
    return LLMReply(text=None, tool_calls=[ToolCall(id, name, arguments)],
                    prompt_tokens=10, completion_tokens=5, model="scripted")
