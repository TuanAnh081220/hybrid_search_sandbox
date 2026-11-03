"""Fusion checks. The worked examples come from the fusion step plan; the
ranx checks compare our hand-written fusion with a reference library on
real SciFact rankings (skipped if those rankings are not saved yet)."""

from __future__ import annotations

import warnings

import pytest

from lab.common.types import Hit
from lab.search import rankings as rk
from lab.search.evaluate import score
from lab.search.fusion.convex import Convex
from lab.search.fusion.offline import load_inputs
from lab.search.fusion.rrf import RRF

warnings.filterwarnings("ignore", category=SyntaxWarning)


def hits(*pairs):
    return [Hit(d, s) for d, s in pairs]


BM25 = hits(("A", 12), ("B", 8), ("C", 2))
DENSE = hits(("B", 0.82), ("D", 0.80), ("A", 0.60))


def ids(hs):
    return [h.doc_id for h in hs]


def test_rrf_worked_example():
    fused = RRF(k=60).fuse([BM25, DENSE], 10)
    assert ids(fused) == ["B", "A", "D", "C"]
    assert [round(h.score, 5) for h in fused] == [0.03252, 0.03227, 0.01613, 0.01587]


def test_convex_minmax_worked_example():
    assert ids(Convex(0.5, "minmax").fuse([BM25, DENSE], 10)) == ["B", "A", "D", "C"]
    fused = Convex(0.8, "minmax").fuse([BM25, DENSE], 10)
    assert ids(fused) == ["B", "D", "A", "C"]
    assert [round(h.score, 2) for h in fused] == [0.92, 0.73, 0.2, 0.0]


@pytest.mark.parametrize("norm", ["minmax", "zscore"])
def test_convex_endpoints_keep_one_list_order(norm):
    # alpha = 0 is BM25 only, then docs BM25 missed; alpha = 1 is dense only.
    assert ids(Convex(0.0, norm).fuse([BM25, DENSE], 10))[:3] == ["A", "B", "C"]
    assert ids(Convex(1.0, norm).fuse([BM25, DENSE], 10))[:3] == ["B", "D", "A"]


def test_found_doc_beats_missing_doc_for_single_hit_list():
    # Regression: a 1-hit list once gave missing docs the same score as its hit.
    one = hits(("X", 4.3))
    assert ids(Convex(0.0, "minmax").fuse([one, DENSE], 10))[0] == "X"
    assert ids(Convex(0.0, "zscore").fuse([one, DENSE], 10))[0] == "X"


def test_degenerate_inputs():
    tied = hits(("A", 1.0), ("B", 1.0))
    assert len(Convex(0.5, "minmax").fuse([tied, tied], 10)) == 2
    assert ids(RRF().fuse([hits(("A", 1)), hits(("B", 1))], 10)) == ["A", "B"]
    assert Convex(0.5).fuse([[], []], 10) == []


needs_rankings = pytest.mark.skipif(
    not (rk.path_for("scifact", "bm25").exists() and rk.path_for("scifact", "dense").exists()),
    reason="run `lab search` for bm25 and dense on scifact first",
)


def _ranx_runs(depth=1000):
    from ranx import Run

    inputs = load_inputs("scifact", ["bm25", "dense"], depth)
    runs = [Run({q: {h.doc_id: h.score for h in lists[i]} for q, lists in inputs.items() if lists[i]})
            for i in range(2)]
    return inputs, runs


def _labels():
    from lab.common.datasets import load_beir

    return load_beir("scifact").labels


@needs_rankings
def test_rrf_matches_ranx():
    from ranx import fuse

    inputs, runs = _ranx_runs()
    ours = {q: RRF(60).fuse(lists, 1000) for q, lists in inputs.items()}
    theirs = fuse(runs, method="rrf", params={"k": 60}).to_dict()
    labels = _labels()
    theirs_hits = {q: sorted((Hit(d, s) for d, s in docs.items()), key=lambda h: (-h.score, h.doc_id))
                   for q, docs in theirs.items()}
    assert score(ours, labels)["ndcg@10"] == pytest.approx(score(theirs_hits, labels)["ndcg@10"], abs=1e-4)


@needs_rankings
def test_convex_minmax_matches_ranx_wsum():
    from ranx import fuse

    inputs, runs = _ranx_runs()
    a = 0.5
    ours = {q: Convex(a, "minmax").fuse(lists, 1000) for q, lists in inputs.items()}
    theirs = fuse(runs, norm="min-max", method="wsum", params={"weights": [1 - a, a]}).to_dict()
    labels = _labels()
    theirs_hits = {q: sorted((Hit(d, s) for d, s in docs.items()), key=lambda h: (-h.score, h.doc_id))
                   for q, docs in theirs.items()}
    # ranx gives a missing doc exactly 0, we give it 0 - 1e-6: same order up to ties.
    assert score(ours, labels)["ndcg@10"] == pytest.approx(score(theirs_hits, labels)["ndcg@10"], abs=2e-3)
