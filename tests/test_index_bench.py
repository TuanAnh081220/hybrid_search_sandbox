"""Index benchmark on random vectors and a fake embedder (no download)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lab.common.datasets.beir import BeirData
from lab.common.datasets.hotpotqa import HotpotQAData, nested_corpus
from lab.common.types import Doc
from lab.search import index_bench as ib
from lab.search.retrievers.embedders.interface import Embedder
from lab.search.retrievers.vector_stores.faiss_store import FaissStore


def test_nested_corpus_is_dev_first_then_a_stable_prefix():
    dev = HotpotQAData("d", [Doc("a", "A", ""), Doc("b", "B", "")], {}, {})
    extra = [Doc(i, i, "") for i in ["b", "c", "d", "e", "f", "c"]]  # b is in dev, c repeats
    full = nested_corpus(dev, extra, None)
    assert [d.doc_id for d in full[:2]] == ["a", "b"]
    assert sorted(d.doc_id for d in full[2:]) == ["c", "d", "e", "f"]
    small = nested_corpus(dev, reversed(extra), 4)  # source order does not matter
    assert [d.doc_id for d in small] == [d.doc_id for d in full[:4]]
    with pytest.raises(ValueError):
        nested_corpus(dev, extra, 1)


def test_expand_builds_each_grid_point_and_keeps_the_query_knob_as_a_sweep():
    builds = ib.expand({"index": "hnsw", "hnsw_m": [8, 16], "ef_construction": 40, "ef_search": [10, 64]})
    assert builds == [({"index": "hnsw", "hnsw_m": 8, "ef_construction": 40}, [10, 64]),
                      ({"index": "hnsw", "hnsw_m": 16, "ef_construction": 40}, [10, 64])]
    assert ib.expand({"index": "ivf", "nprobe": 4}) == [({"index": "ivf"}, [4])]


def test_recall_vs_exact():
    exact = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    ann = np.array([[4, 3, 2, 1], [5, 6, 0, 9]])
    assert ib.recall_vs_exact(ann, exact, 4).tolist() == [1.0, 0.5]


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf"])
def test_faiss_store_kinds_find_an_exact_copy(kind):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(500, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    store = FaissStore(index=kind, hnsw_m=8, ef_search=64, nlist=8, nprobe=8)
    store.add([f"d{i}" for i in range(500)], v)
    assert [hits[0].doc_id for hits in store.search(v[:5], 1)] == [f"d{i}" for i in range(5)]


class FakeEmbedder(Embedder):
    """Vectors from a hash of the text, so the same text gets the same vector."""

    name, dim = "fake", 16

    @property
    def cache_key(self) -> str:
        return "fake"

    def _vec(self, t: str) -> np.ndarray:
        v = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_docs(self, texts):
        return np.stack([self._vec(t) for t in texts])


def test_run_index_bench_end_to_end(tmp_path, monkeypatch):
    docs = [Doc(f"d{i}", "", f"doc {i}") for i in range(400)]
    # Each query's text equals one doc's text, and that doc is its label.
    data = BeirData("fake", docs, {f"q{i}": f"doc {i}" for i in range(20)},
                    {f"q{i}": {f"d{i}": 1} for i in range(20)})
    monkeypatch.setattr(ib, "load_data", lambda name: data)
    monkeypatch.setattr(ib, "TUNING", tmp_path)
    monkeypatch.setattr(ib, "PLOTS", tmp_path)
    cfg = {"name": "t", "dataset": "fake", "tiers": [200, None], "embedder": FakeEmbedder(),
           "cache_dir": str(tmp_path / "cache"), "repeats": 1, "gold_metrics": ["recall@5"],
           "indexes": [{"index": "hnsw", "hnsw_m": 8, "ef_search": [10, 64]},
                       {"index": "ivf", "nlist": 8, "nprobe": [1, 8]}]}
    df = pd.read_csv(ib.run_index_bench(cfg))
    assert sorted(df.n_docs.unique()) == [200, 400]
    assert len(df) == 2 * 5  # exact + 2 hnsw + 2 ivf, per tier
    exact = df[df.setting == "exact"]
    assert (exact["recall@10"] == 1).all() and (exact.index_class == "IndexFlatIP").all()
    # The 20 labelled docs sit in the first 200, so exact search finds each one first.
    assert (exact["recall@5"] == 1).all()
    assert (df.ntotal == df.n_docs).all()
    # Probing every IVF cell is exact search.
    assert (df[(df["index"] == "ivf") & (df.nprobe == 8)]["recall@10"] == 1).all()
    assert set(df[df["index"] == "hnsw"].index_class) == {"IndexHNSWFlat"}
    assert len(list((tmp_path / "cache").glob("fake_*.npy"))) == 1  # vectors cached once, parts removed
    assert ib.index_bench_plot(tmp_path / "index_bench_t_fake.csv").exists()
