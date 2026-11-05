"""IRCoT's loop on a scripted LLM and a fake search. No network, no models."""

from __future__ import annotations

from lab.agents.ircot import IRCoTAgent, answer_in, first_sentence
from lab.agents.tools import SearchTool
from lab.common.types import Doc, Hit
from lab.llm.fake import ScriptedLLM, text

Q = "In what city was the director of Foo born?"
CORPUS = [Doc(f"d{i}", f"Title {i}", f"Paragraph number {i}.") for i in range(100)]


class PagedSearcher:
    """Each query returns the next `step` new docs, plus the first doc again (a duplicate)."""

    def __init__(self, step=4):
        self.queries, self.step, self.at = [], step, 0

    def search(self, query, top_k=10):
        self.queries.append(query)
        ids = [0] + list(range(self.at + 1, self.at + 1 + self.step))
        self.at += self.step
        return [Hit(f"d{i}", 1.0) for i in ids][:top_k]


def agent(replies, **kw):
    llm, searcher = ScriptedLLM(replies), PagedSearcher()
    return IRCoTAgent(llm, SearchTool(searcher, CORPUS), **kw), llm, searcher


def paragraphs_in(prompt):
    return {d.doc_id for d in CORPUS if f"{d.title}\n" in prompt}


def test_stops_when_a_sentence_contains_answer_is():
    a, llm, searcher = agent([text("The director is Bar."), text("So the answer is: Paris."),
                              text("Reasoning.\nAnswer: Paris")])
    t = a.answer("q1", Q)
    assert t.stop_reason == "answered" and t.prediction == "Paris" and t.cot_answer == "Paris"
    assert t.n_llm_calls == 3 and t.n_searches == 2  # the answer sentence is not searched
    assert searcher.queries == [Q, "The director is Bar."]


def test_stops_after_8_steps_and_the_reader_still_answers():
    a, llm, searcher = agent([text(f"Fact {i}.") for i in range(8)] + [text("Answer: Paris")])
    t = a.answer("q1", Q)
    assert t.stop_reason == "step_limit" and t.prediction == "Paris" and t.cot_answer == ""
    assert t.n_llm_calls == 9 and not llm.replies


def test_keeps_only_the_first_sentence_and_searches_with_it():
    a, llm, searcher = agent([text("The director is Bar. Bar was born in Paris. So the answer is: Paris."),
                              text("So the answer is: Paris."), text("Answer: Paris")])
    t = a.answer("q1", Q)
    assert searcher.queries == [Q, "The director is Bar."]
    assert "Bar was born in Paris" not in llm.requests[1]["messages"][-1]["content"]
    assert llm.requests[1]["messages"][-1]["content"].endswith("A: The director is Bar.")
    assert t.steps[1].text == "The director is Bar."


def test_each_turn_sees_the_reasoning_so_far_after_the_demonstrations():
    a, llm, _ = agent([text("One."), text("Two."), text("So the answer is: X."), text("Answer: X")])
    a.answer("q1", Q)
    msgs = llm.requests[2]["messages"]
    assert msgs[0]["role"] == "system" and "A: One. Two." in msgs[-1]["content"]
    demos = msgs[1:-1]
    assert [m["role"] for m in demos[:2]] == ["user", "assistant"]
    assert demos[0]["content"].count("Mack Rides") > 1 and demos[0]["content"].endswith("A:")
    assert demos[1]["content"] == "The Lost Gravity (roller coaster) was manufactured by Mack Rides."
    assert demos[2]["content"] == "A: The Lost Gravity (roller coaster) was manufactured by Mack Rides."
    assert demos[5]["content"] == "So the answer is: Germany."
    replies = [m["content"] for m in demos if m["role"] == "assistant"]
    assert all(first_sentence(r) == r for r in replies)  # one sentence per turn
    assert sum("answer is:" in r for r in replies) == 3  # three demonstrations


def test_at_most_15_paragraphs_no_duplicates():
    a, llm, searcher = agent([text(f"Fact {i}.") for i in range(8)] + [text("Answer: Paris")])
    t = a.answer("q1", Q)
    assert len(t.seen_doc_ids) == 15 == len(set(t.seen_doc_ids))
    ids = [i for s in t.steps if s.kind == "search" for i in s.doc_ids]
    assert ids == t.seen_doc_ids
    assert len(searcher.queries) < 9  # once full it stops searching but keeps reasoning
    assert any(s.kind == "thought" for s in t.steps)


def test_reader_sees_exactly_the_collected_paragraphs_and_no_demonstrations():
    a, llm, _ = agent([text("Fact one."), text("So the answer is: X."), text("Answer: X")])
    t = a.answer("q1", Q)
    reader = llm.requests[-1]["messages"]
    assert len(reader) == 1
    assert paragraphs_in(reader[0]["content"]) == set(t.seen_doc_ids)
    assert len(t.seen_doc_ids) == 9  # 5 from the question + 4 new from the sentence
    assert "Mack Rides" not in reader[0]["content"] and "Fact one" not in reader[0]["content"]


def test_empty_reply_goes_straight_to_the_reader():
    a, llm, _ = agent([text(""), text("Answer: X")])
    t = a.answer("q1", Q)
    assert t.stop_reason == "no_reasoning" and t.prediction == "X" and t.n_llm_calls == 2


def test_first_sentence_keeps_abbreviations_together():
    assert first_sentence("J. K. Rowling wrote it. Next.") == "J. K. Rowling wrote it."
    assert first_sentence("He moved to St. Louis in 1990. Then more.") == "He moved to St. Louis in 1990."
    assert first_sentence("Sonata No. 4 in A minor, Op. 23, is one. Next.") == "Sonata No. 4 in A minor, Op. 23, is one."
    assert first_sentence("Hurricane No. 1 formed in 1996. Then more.") == "Hurricane No. 1 formed in 1996."
    assert first_sentence("So the answer is: U.S. Army.") == "So the answer is: U.S. Army."
    assert first_sentence('He said "stop." Then left.') == 'He said "stop."'
    assert first_sentence("Totally Spies! The Movie is a film. Next.") == "Totally Spies! The Movie is a film."
    assert first_sentence("Line one\nLine two.") == "Line one"
    assert first_sentence("  no ending  ") == "no ending"
    assert first_sentence(None) == ""


def test_answer_in():
    assert answer_in("So the answer is: U.S. Army.") == "U.S. Army"
    assert answer_in("So the Answer is: **Paris**") == "Paris"
    assert answer_in("The answer is Paris.") is None
