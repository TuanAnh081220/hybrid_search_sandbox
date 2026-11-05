"""Answer scoring, checked on cases from HotpotQA's official script."""

from lab.agents.evaluate import exact_match, f1, gold_recall, lenient_match, normalize
from lab.agents.interface import Trace
from lab.agents.baselines import parse_answer


def test_normalize_drops_case_punctuation_and_articles():
    assert normalize("The  Eiffel Tower!") == "eiffel tower"
    assert normalize("a U.S. city") == "us city"


def test_exact_match():
    assert exact_match("the Eiffel tower", "Eiffel Tower") == 1.0
    assert exact_match("Eiffel Tower in Paris", "Eiffel Tower") == 0.0


def test_f1_partial_overlap():
    # pred 3 words, gold 2, 2 shared: P = 2/3, R = 1, F1 = 0.8
    assert abs(f1("Eiffel Tower Paris", "Eiffel Tower") - 0.8) < 1e-9
    assert f1("London", "Paris") == 0.0


def test_yes_no_must_match_exactly():
    assert f1("no", "yes") == 0.0
    assert f1("yes it is", "yes") == 0.0
    assert f1("Yes", "yes") == 1.0


def test_gold_recall():
    t = Trace("q", "?", seen_doc_ids=["a", "x"])
    assert gold_recall(t, ["a", "b"]) == 0.5
    assert gold_recall(Trace("q", "?", seen_doc_ids=["a", "b"]), ["a", "b"]) == 1.0
    assert gold_recall(Trace("q", "?"), ["a", "b"]) == 0.0


def test_parse_answer():
    assert parse_answer("Nolan was born in London.\nAnswer: London.") == "London"
    assert parse_answer("**Answer:** yes") == "yes"
    assert parse_answer("answer: 1966\nanswer: 1970") == "1970"
    assert parse_answer("Paris") == "Paris"
    assert parse_answer(None) == ""


def test_lenient_match():
    assert lenient_match("Bartók", "Béla Viktor János Bartók") == 1.0
    assert lenient_match("Rumi", "Rumi (30 September 1207 – 17 December 1273), was a poet") == 1.0
    assert lenient_match("Béla Viktor János Bartók", "Bartók") == 1.0
    assert lenient_match("no", "no, it is not") == 0.0      # yes/no stays strict
    assert lenient_match("Art", "Arthur") == 0.0            # whole words only
    assert lenient_match("", "London") == 0.0
