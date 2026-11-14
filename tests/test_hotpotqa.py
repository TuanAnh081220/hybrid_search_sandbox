"""HotpotQA loader on a hand-made fixture (no download)."""

from __future__ import annotations

from lab.common.datasets.hotpotqa import build, doc_id


def row(qid, question, answer, type_, paragraphs, gold_titles):
    return {
        "id": qid, "question": question, "answer": answer, "type": type_,
        "context": {"title": [t for t, _ in paragraphs], "sentences": [s for _, s in paragraphs]},
        "supporting_facts": {"title": gold_titles, "sent_id": [0] * len(gold_titles)},
    }


ROWS = [
    row("q1", "Where was the director of Inception born?", "London", "bridge",
        [("Inception", ["Inception is a film", " directed by Christopher Nolan."]),
         ("Christopher Nolan", ["Christopher Nolan was born in London."]),
         ("Memento", ["Memento is a film."])],
        ["Inception", "Christopher Nolan", "Inception"]),
    row("q2", "Were Memento and Inception directed by the same person?", "yes", "comparison",
        [("Memento", ["Memento is a film."]),
         ("Inception", ["Inception is a film", " directed by Christopher Nolan."])],
        ["Memento", "Inception"]),
]


def test_ids_have_no_whitespace_and_titles_are_kept():
    data = build(ROWS, "fixture")
    for d in data.corpus:
        assert " " not in d.doc_id
    assert {d.title for d in data.corpus} == {"Inception", "Christopher Nolan", "Memento"}


def test_shared_paragraph_becomes_one_doc():
    data = build(ROWS, "fixture")
    assert len(data.corpus) == 3
    inception = next(d for d in data.corpus if d.title == "Inception")
    assert inception.text == "Inception is a film directed by Christopher Nolan."


def test_labels_hold_the_gold_paragraphs_once():
    data = build(ROWS, "fixture")
    assert data.labels["q1"] == {doc_id("Inception"): 1, doc_id("Christopher Nolan"): 1}
    assert set(data.labels["q2"]) == {doc_id("Memento"), doc_id("Inception")}


def test_answers_and_types():
    data = build(ROWS, "fixture")
    assert data.answers == {"q1": "London", "q2": "yes"}
    assert data.types == {"q1": "bridge", "q2": "comparison"}
    assert data.queries["q2"].startswith("Were Memento")


def test_pooled_keeps_the_whole_corpus_but_only_the_chosen_questions():
    from lab.common.datasets.hotpotqa import restrict

    full = build(ROWS, "fixture")
    pooled = restrict(full, ["q2"])
    assert len(pooled.corpus) == len(full.corpus) == 3
    assert list(pooled.queries) == ["q2"] and set(pooled.labels) == {"q2"}
    assert pooled.answers == {"q2": "yes"} and pooled.types == {"q2": "comparison"}
