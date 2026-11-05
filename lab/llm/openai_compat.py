"""Any server with the OpenAI-style chat API: DeepSeek now, Ollama or vLLM later.

The API key is read from the environment variable the config names
(`api_key_env`), never from the config itself, and is never logged or cached.
Rate-limit, timeout and server errors are retried by the openai client with a
growing wait (`max_retries`).
"""

from __future__ import annotations

import os
import time
from typing import Any

from lab.llm.interface import LLM, LLMReply, ToolCall


class MissingAPIKey(RuntimeError):
    pass


class OpenAICompatLLM(LLM):
    def __init__(self, base_url: str, model: str, api_key_env: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512, timeout: float = 60.0,
                 max_retries: int = 5, extra_body: dict[str, Any] | None = None):
        if api_key_env:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise MissingAPIKey(
                    f"environment variable {api_key_env} is not set. Put the key in your shell "
                    f"profile or in .env (gitignored) and run with `uv run --env-file .env ...`."
                )
        else:
            api_key = "not-needed"  # local servers (Ollama, vLLM) accept any key
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.base_url, self.model = base_url, model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.extra_body = extra_body or {}

    def cache_id(self) -> dict[str, Any]:
        return {"base_url": self.base_url, "model": self.model, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "extra_body": self.extra_body}

    def chat(self, messages, tools=None, tool_choice="auto") -> LLMReply:
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature,
            max_tokens=self.max_tokens, **kwargs,
        )
        seconds = time.perf_counter() - t0
        choice = resp.choices[0]
        msg = choice.message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "")
                 for c in (msg.tool_calls or [])]
        usage = resp.usage
        return LLMReply(
            text=msg.content, tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_tokens=_cached_tokens(usage),
            seconds=round(seconds, 3), model=resp.model or self.model,
            finish_reason=choice.finish_reason or "",
        )


def _cached_tokens(usage: Any) -> int:
    if usage is None:
        return 0
    # DeepSeek reports prompt_cache_hit_tokens; OpenAI-style servers use prompt_tokens_details.
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if hit is None and getattr(usage, "model_extra", None):
        hit = usage.model_extra.get("prompt_cache_hit_tokens")
    if hit is None:
        details = getattr(usage, "prompt_tokens_details", None)
        hit = getattr(details, "cached_tokens", None) if details else None
    return int(hit or 0)
