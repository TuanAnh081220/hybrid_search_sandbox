"""Agents on a scripted LLM and a tiny corpus. No network, no models."""

from __future__ import annotations

import json

from lab.agents.baselines import ClosedBook, Oracle, SingleRAG
from lab.agents.react import ReActAgent
from lab.agents.tools import SearchTool
from lab.common.datasets.hotpotqa import HotpotQAData
from lab.common.types import Doc, Hit
from lab.llm.cache import CachedLLM
from lab.llm.fake import ScriptedLLM, call, text
from lab.llm.interface import LLMReply, ToolCall

CORPUS = [
    Doc("d_inception", "Inception", "Inception is a 2010 film directed by Christopher Nolan."),
    Doc("d_nolan", "Christopher Nolan", "Christopher Nolan was born in London."),
    Doc("d_memento", "Memento", "Memento is a 2000 film."),
]
Q = "Where was the director of Inception born?"


class KeywordSearcher:
    """Stands in for phase 1's Searcher: docs sharing the most words, in order."""

    def search(self, query, top_k=10):
        words = set(query.lower().split())
        scored = [(len(words & set(d.full_text.lower().split())), d.doc_id) for d in CORPUS]
        return [Hit(i, s) for s, i in sorted(scored, reverse=True) if s > 0][:top_k]


def data():
    d = HotpotQAData("fixture", CORPUS, {"q1": Q}, {"q1": {"d_inception": 1, "d_nolan": 1}})
    d.answers, d.types = {"q1": "London"}, {"q1": "bridge"}
    return d


def tool(top_k=2):
    return SearchTool(KeywordSearcher(), CORPUS, top_k=top_k)


def test_closed_book_sends_only_the_question():
    llm = ScriptedLLM([text("I think so.\nAnswer: London")])
    t = ClosedBook(llm, tool(), data()).answer("q1", Q)
    assert t.prediction == "London" and t.n_searches == 0 and t.seen_doc_ids == []
    assert Q in llm.requests[0]["messages"][0]["content"]
    assert "Christopher Nolan was born" not in llm.requests[0]["messages"][0]["content"]


def test_single_rag_puts_the_top_k_in_the_prompt():
    llm = ScriptedLLM([text("Answer: London")])
    t = SingleRAG(llm, tool(), data(), top_k=1).answer("q1", Q)
    prompt = llm.requests[0]["messages"][0]["content"]
    assert t.n_searches == 1 and len(t.seen_doc_ids) == 1
    assert "[1] " in prompt and "[2] " not in prompt


def test_oracle_sees_exactly_the_gold_paragraphs():
    llm = ScriptedLLM([text("Answer: London")])
    t = Oracle(llm, tool(), data()).answer("q1", Q)
    prompt = llm.requests[0]["messages"][0]["content"]
    assert sorted(t.seen_doc_ids) == ["d_inception", "d_nolan"]
    assert "born in London" in prompt and "directed by Christopher Nolan" in prompt
    assert "Memento" not in prompt and t.n_searches == 0


def test_react_search_then_finish():
    llm = ScriptedLLM([
        call("search", json.dumps({"query": "Inception director"})),
        call("search", json.dumps({"query": "Christopher Nolan born"}), id="call_2"),
        call("finish", json.dumps({"answer": "London"}), id="call_3"),
    ])
    t = ReActAgent(llm, tool(), data()).answer("q1", Q)
    assert t.prediction == "London" and t.stop_reason == "answered"
    assert t.n_searches == 2 and t.n_llm_calls == 3
    assert {"d_inception", "d_nolan"} <= set(t.seen_doc_ids)
    last = llm.requests[-1]["messages"]
    assert last[-1]["role"] == "tool" and "born in London" in last[-1]["content"]
    assert last[-2]["role"] == "assistant" and last[-2]["tool_calls"][0]["id"] == "call_2"


def test_react_step_limit_forces_an_answer():
    llm = ScriptedLLM([call("search", '{"query": "Inception"}', id=f"c{i}") for i in range(3)]
                      + [text("Answer: London")])
    t = ReActAgent(llm, tool(), data(), max_steps=3).answer("q1", Q)
    assert t.stop_reason == "step_limit" and t.prediction == "London"
    assert t.n_llm_calls == 4 and t.n_searches == 3
    assert llm.requests[-1]["tool_choice"] == "none"
    assert t.steps[-1].kind == "forced_answer"


def test_react_malformed_arguments_go_back_as_an_error():
    llm = ScriptedLLM([call("search", "{not json"), call("finish", '{"answer": "London"}', id="c2")])
    t = ReActAgent(llm, tool(), data()).answer("q1", Q)
    assert t.prediction == "London"
    assert any(s.kind == "error" for s in t.steps)
    assert "could not parse" in llm.requests[1]["messages"][-1]["content"]


def test_react_text_without_tool_call_is_the_answer():
    llm = ScriptedLLM([text("The director was born in London.\nAnswer: London")])
    t = ReActAgent(llm, tool(), data()).answer("q1", Q)
    assert t.prediction == "London" and t.n_searches == 0


def test_react_two_calls_in_one_turn():
    both = LLMReply(text="Searching both.", model="scripted", tool_calls=[
        ToolCall("a", "search", '{"query": "Inception director"}'),
        ToolCall("b", "search", '{"query": "Christopher Nolan born"}')])
    llm = ScriptedLLM([both, call("finish", '{"answer": "London"}', id="c")])
    t = ReActAgent(llm, tool(), data()).answer("q1", Q)
    assert t.n_searches == 2
    tool_msgs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]


def test_runner_end_to_end(tmp_path, monkeypatch):
    """Config -> traces -> scores row, with the data, searcher and LLM faked."""
    import lab.agents.experiment as ex
    import lab.agents.evaluate as ev

    monkeypatch.setattr(ex, "load_data", lambda name: data())
    monkeypatch.setattr(ex, "TRACES", tmp_path / "traces")
    monkeypatch.setattr(ev, "AGENT_SCORES_CSV", tmp_path / "scores.csv")
    monkeypatch.setattr(ex, "save_agent_scores", lambda row: ev.save_agent_scores(row, tmp_path / "scores.csv"))
    replies = [call("search", '{"query": "Inception director"}'), call("finish", '{"answer": "London"}', id="c2")]
    monkeypatch.setattr(ex, "build_llm", lambda cfg: ScriptedLLM(list(replies)))
    import lab.search.searcher as srch
    monkeypatch.setattr(srch, "build_searcher", lambda cfg: type("S", (), {
        "index": lambda self, c: None, "search": KeywordSearcher().search})())
    cfg = {"name": "react_test", "dataset": "fixture", "search": {"retrievers": []},
           "llm": {"type": "scripted", "price_per_m": {"input": 1.0, "output": 2.0}},
           "agent": {"type": "react", "max_steps": 3, "top_k": 2}}
    row = ex.run_agent_experiment(cfg, workers=2)
    assert row["n"] == 1 and row["em"] == 1.0 and row["gold_recall"] == 0.5
    assert row["searches_per_q"] == 1 and row["cost_total_usd"] > 0
    assert (tmp_path / "traces" / "react_test.jsonl").exists()
    # A rerun skips answered questions: no LLM calls (the scripted LLM would be rebuilt empty).
    monkeypatch.setattr(ex, "build_llm", lambda cfg: ScriptedLLM([]))
    row2 = ex.run_agent_experiment(cfg)
    assert row2["em"] == 1.0


def test_runner_records_errors_instead_of_crashing(tmp_path, monkeypatch):
    import lab.agents.experiment as ex
    import lab.agents.evaluate as ev

    monkeypatch.setattr(ex, "load_data", lambda name: data())
    monkeypatch.setattr(ex, "TRACES", tmp_path / "traces")
    monkeypatch.setattr(ex, "save_agent_scores", lambda row: ev.save_agent_scores(row, tmp_path / "s.csv"))
    monkeypatch.setattr(ex, "build_llm", lambda cfg: ScriptedLLM([RuntimeError("API down")]))
    cfg = {"name": "cb", "dataset": "fixture", "llm": {"type": "scripted"}, "agent": {"type": "closed-book"}}
    row = ex.run_agent_experiment(cfg)
    assert row["error_rate"] == 1.0 and row["em"] == 0.0


def test_seconds_count_reply_times_even_from_the_disk_cache(tmp_path):
    def reply(tool_call=None, content=None, finish="stop"):
        return LLMReply(text=content, tool_calls=[tool_call] if tool_call else [], seconds=1.0,
                        prompt_tokens=10, completion_tokens=5, model="scripted", finish_reason=finish)

    script = [reply(ToolCall("a", "search", '{"query": "Inception director"}'), finish="tool_calls"),
              reply(ToolCall("b", "finish", '{"answer": "London"}'), finish="tool_calls")]
    fresh = CachedLLM(ScriptedLLM(script), tmp_path)
    first = ReActAgent(fresh, tool(), data()).answer("q1", Q)
    assert (fresh.hits, fresh.misses) == (0, 2)
    assert 2.0 <= first.seconds < 2.5

    # The rerun has no replies left: everything must come from the cache.
    cached = CachedLLM(ScriptedLLM([]), tmp_path)
    second = ReActAgent(cached, tool(), data()).answer("q1", Q)
    assert (cached.hits, cached.misses) == (2, 0)
    assert 2.0 <= second.seconds < 2.5
    assert second.wall_seconds < 1.0
    assert second.finish_reasons == ["tool_calls", "tool_calls"]


def test_limit_run_goes_to_trials_not_scores(tmp_path, monkeypatch):
    import pandas as pd

    import lab.agents.evaluate as ev
    import lab.agents.experiment as ex

    scores, trials = tmp_path / "scores.csv", tmp_path / "trials.csv"
    monkeypatch.setattr(ex, "load_data", lambda name: data())
    monkeypatch.setattr(ex, "TRACES", tmp_path / "traces")
    monkeypatch.setattr(ex, "AGENT_TRIALS_CSV", trials)
    monkeypatch.setattr(ex, "save_agent_scores",
                        lambda row, path=scores: ev.save_agent_scores(row, path))
    monkeypatch.setattr(ex, "build_llm", lambda cfg: ScriptedLLM([text("Answer: London")]))
    cfg = {"name": "cb", "dataset": "fixture", "llm": {"type": "scripted"}, "agent": {"type": "closed-book"}}
    ex.run_agent_experiment(cfg, limit=1)
    assert pd.read_csv(trials)["name"].tolist() == ["cb_n1"] and not scores.exists()


def test_paired_bootstrap():
    from lab.agents.compare import paired_bootstrap

    assert paired_bootstrap([1, 1, 1], [0, 0, 0]) == (1.0, 1.0, 1.0)
    mean, low, high = paired_bootstrap([1, 0] * 50, [0, 0] * 50)
    assert mean == 0.5 and 0.39 < low < 0.5 < high < 0.61
    assert paired_bootstrap([1, 0] * 50, [0, 0] * 50) == (mean, low, high)  # same seed, same range
