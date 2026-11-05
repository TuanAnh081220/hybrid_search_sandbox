"""lab/llm: disk cache, key handling, reply parsing. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lab.llm.cache import CachedLLM
from lab.llm.fake import ScriptedLLM, call, text
from lab.llm.openai_compat import MissingAPIKey, OpenAICompatLLM

MSGS = [{"role": "user", "content": "Who directed Inception?"}]


def test_same_request_is_served_from_disk(tmp_path):
    inner = ScriptedLLM([text("Christopher Nolan")])
    llm = CachedLLM(inner, tmp_path)
    first = llm.chat(MSGS)
    second = llm.chat(MSGS)
    assert len(inner.requests) == 1
    assert not first.from_cache and second.from_cache
    assert second.text == "Christopher Nolan"


def test_changed_message_or_tools_miss(tmp_path):
    inner = ScriptedLLM([text("a"), text("b"), text("c")])
    llm = CachedLLM(inner, tmp_path)
    llm.chat(MSGS)
    llm.chat([{"role": "user", "content": "Who directed Memento?"}])
    llm.chat(MSGS, tools=[{"type": "function", "function": {"name": "search"}}])
    assert len(inner.requests) == 3


def test_tool_calls_survive_the_cache(tmp_path):
    llm = CachedLLM(ScriptedLLM([call("search", '{"query": "x"}')]), tmp_path)
    llm.chat(MSGS)
    reply = llm.chat(MSGS)
    assert reply.tool_calls[0].name == "search"
    assert reply.as_message()["tool_calls"][0]["function"]["arguments"] == '{"query": "x"}'


def test_missing_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("LAB_TEST_KEY", raising=False)
    with pytest.raises(MissingAPIKey, match="LAB_TEST_KEY"):
        OpenAICompatLLM("https://example.invalid", "m", api_key_env="LAB_TEST_KEY")


def fake_response(content=None, tool_calls=None, **usage):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], model="deepseek-v4.1-flash",
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=7, **usage))


def test_reply_parsing_and_key_never_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_TEST_KEY", "sk-secret-123")
    backend = OpenAICompatLLM("https://example.invalid", "deepseek-flash", api_key_env="LAB_TEST_KEY",
                              extra_body={"thinking": {"type": "disabled"}})
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="search", arguments='{"query": "q"}'))
    seen = {}

    def create(**kw):
        seen.update(kw)
        return fake_response(tool_calls=[tc], prompt_cache_hit_tokens=64)

    monkeypatch.setattr(backend.client.chat.completions, "create", create)
    llm = CachedLLM(backend, tmp_path)
    reply = llm.chat(MSGS, tools=[{"type": "function", "function": {"name": "search"}}])
    assert reply.tool_calls[0].arguments == '{"query": "q"}'
    assert (reply.prompt_tokens, reply.completion_tokens, reply.cached_tokens) == (100, 7, 64)
    assert reply.model == "deepseek-v4.1-flash" and reply.finish_reason == "tool_calls"
    assert seen["extra_body"] == {"thinking": {"type": "disabled"}}
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert "sk-secret-123" not in files[0].read_text()
    assert "sk-secret-123" not in json.dumps(backend.cache_id())
