"""Reranker checks. Each one catches a mistake that would still produce
believable numbers. The fake model needs no download and gives known scores."""

from __future__ import annotations

import warnings
import zlib

import numpy as np
import pytest

from lab.common.types import Doc, Hit
from lab.search import rankings as rk
from lab.search import rerank_offline as ro
from lab.search.evaluate import score
from lab.search.rerankers.cross_encoder import CrossEncoderReranker, reorder
from lab.search.retrievers.interface import Retriever
from lab.search.searcher import Searcher

warnings.filterwarnings("ignore", category=SyntaxWarning)


class FakeReranker(CrossEncoderReranker):
    """The real class with the model replaced: a pair's score comes from its text."""

    def __init__(self, depth=100):
        self.model_name, self.depth, self.max_length = "fake", depth, 512
        self.texts = {}
        self.pairs_scored = 0

    def score_pairs(self, pairs):
        self.pairs_scored += len(pairs)
        return np.array([zlib.crc32(f"{q}|{self.texts[d]}".encode()) / 2**32 * 20 - 10
                         for q, d in pairs])


class SavedRetriever(Retriever):
    """Replays fixed results, as a live first stage would return them."""

    name = "saved"

    def __init__(self, hits):
        self.hits = hits

    def index(self, corpus):
        pass

    def search(self, query, k):
        return self.hits[query][:k]


def first_stage(n=8):
    # Scores on a different scale from the fake model's, like BM25 next to logits.
    return [Hit(f"d{i}", 50.0 - i) for i in range(n)]


def ids(hs):
    return [h.doc_id for h in hs]


@pytest.mark.parametrize("depth", [0, 1, 3, 8, 20])
def test_output_holds_exactly_the_same_documents(depth):
    hits = first_stage()
    scores = list(range(min(depth, len(hits))))
    out = ids(reorder(hits, scores, depth, len(hits)))
    assert len(out) == len(hits) and set(out) == set(ids(hits))


def test_depth_changes_only_the_first_n_positions():
    hits = first_stage()
    out = reorder(hits, [1.0, 3.0, 2.0], 3, len(hits))
    assert ids(out)[:3] == ["d1", "d2", "d0"]
    assert ids(out)[3:] == ids(hits)[3:]


def test_scores_keep_the_new_order_when_evaluation_sorts_by_them():
    # Tail scores of 40+ would jump above logits if they were left as they were.
    out = reorder(first_stage(), [-5.0, -2.0, -9.0], 3, 8)
    values = [h.score for h in out]
    assert values == sorted(values, reverse=True) and len(set(values)) == len(values)


def test_depth_zero_equals_the_first_stage():
    hits = first_stage()
    assert reorder(hits, [], 0, len(hits)) == hits
    assert reorder([], [], 50, 10) == []


def test_known_scores_give_the_expected_order():
    hits = [Hit("a", 3.0), Hit("b", 2.0), Hit("c", 1.0)]
    out = reorder(hits, np.array([0.1, 9.0, 4.0]), 3, 3)
    assert ids(out) == ["b", "c", "a"]  # higher score first, not lower
    assert [h.score for h in out] == [9.0, 4.0, pytest.approx(0.1)]


def test_ties_keep_the_first_stage_order():
    assert ids(reorder(first_stage(3), [1.0, 1.0, 1.0], 3, 3)) == ["d0", "d1", "d2"]


def test_k_cuts_the_result_even_above_depth():
    assert len(reorder(first_stage(), [3.0, 2.0, 1.0, 0.0], 4, 2)) == 2
    assert len(reorder(first_stage(), [3.0, 2.0, 1.0, 0.0], 4, 6)) == 6


def test_wrong_number_of_scores_is_an_error():
    with pytest.raises(ValueError):
        reorder(first_stage(), [1.0], 3, 8)


def test_rerank_scores_only_the_shortlist():
    r = FakeReranker(depth=3)
    r.index([Doc(f"d{i}", "", f"text {i}") for i in range(8)])
    r.rerank("q", first_stage(), 8)
    assert r.pairs_scored == 3


def test_score_cache_survives_a_cut_off_line(tmp_path):
    path = tmp_path / "c.tsv"
    path.write_text("q1\td1\t1.5\nq1\td2\t3.1")  # 3.1 may have been 3.14
    assert ro.load_cache(path) == {("q1", "d1"): 1.5}
    assert path.read_text() == "q1\td1\t1.5\n"  # so the next append starts a clean line


def test_scoring_once_covers_all_first_stages_and_resumes(tmp_path):
    r = FakeReranker()
    r.index([Doc("a", "", "x"), Doc("b", "", "y")])
    path, cache = tmp_path / "c.tsv", {}
    ro.score_missing(r, {"q": "query"}, [("q", "a"), ("q", "b"), ("q", "a")], cache, path)
    assert r.pairs_scored == 2
    cache = ro.load_cache(path)
    ro.score_missing(r, {"q": "query"}, [("q", "a"), ("q", "b")], cache, path)
    assert r.pairs_scored == 2


# Live `lab search` and offline `lab rerank` must not drift apart.

needs_rankings = pytest.mark.skipif(
    not rk.path_for("scifact", "hybrid_convex").exists(),
    reason="run `lab search` for hybrid_convex on scifact first",
)


@needs_rankings
@pytest.mark.parametrize("depth", [20, 100])
def test_live_and_offline_give_the_same_ndcg(depth, tmp_path):
    from lab.common.datasets import load_beir

    data = load_beir("scifact")
    saved, _ = rk.load(rk.path_for("scifact", "hybrid_convex"))
    # Keep it quick; the real model is compared in reports/05_reranking.md.
    qids = sorted(saved)[:50]
    saved = {q: saved[q] for q in qids}
    queries = {q: data.queries[q] for q in qids}

    reranker = FakeReranker(depth=depth)
    reranker.index(data.corpus)
    by_text = {queries[q]: saved[q] for q in qids}
    live_search = Searcher([SavedRetriever(by_text)], reranker=reranker)
    live = {q: live_search.search(queries[q], 1000) for q in qids}

    cache: ro.ScoreCache = {}
    ro.score_missing(reranker, queries, [(q, h.doc_id) for q in qids for h in saved[q][:100]],
                     cache, tmp_path / "c.tsv")
    offline = ro.build_depth(saved, cache, depth, 1000)

    assert {q: ids(h) for q, h in live.items()} == {q: ids(h) for q, h in offline.items()}
    assert score(live, data.labels) == score(offline, data.labels)


def test_searcher_index_gives_the_reranker_its_text():
    # `lab search` and the agents index through Searcher.index. Without this a live
    # cross-encoder has no document text and fails on its first search.
    reranker = FakeReranker(depth=2)
    search = Searcher([SavedRetriever({"q": first_stage(3)})], reranker=reranker)
    search.index([Doc(f"d{i}", "", f"text {i}") for i in range(3)])
    assert len(search.search("q", 3)) == 3
