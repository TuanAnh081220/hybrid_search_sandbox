"""Vector-index benchmark: how many true neighbours does an approximate index
lose, and what speed does it buy?

Exact search (FAISS flat) is the answer key. For each corpus size ("tier")
and each index setting the table reports:

  recall@k            share of the exact top k that the index also returns
                      (mean over queries, and the worst query)
  gold recall@5 etc.  the task metrics against the HotpotQA labels, so a loss
                      in index recall can be traced to what the agent sees
  latency             one query at a time on `threads` threads, `repeats`
                      passes: mean, p50, p95, p99 ms, and queries per second
  build_s, size_mb    build time and index size on disk
  index_class/ntotal  the FAISS class that answered and the vectors it holds,
                      a check that the setting really ran on the right index

Query encoding is timed per tier too, so the table shows how much of a dense
search is the model and how much is the index.

Tiers are prefixes of one corpus (see hotpotqa.nested_corpus), so the doc
vectors are computed once, for the biggest tier, and sliced.
"""

from __future__ import annotations

import itertools
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

from lab.common.datasets import load_data
from lab.common.paths import CACHE, PLOTS, TUNING
from lab.common.types import Doc, Hit
from lab.search.evaluate import score
from lab.search.retrievers.dense import DenseRetriever
from lab.search.retrievers.embedders.interface import Embedder
from lab.search.retrievers.vector_stores.faiss_store import FaissStore

QUERY_KNOB = {"hnsw": "ef_search", "ivf": "nprobe"}


# ---------------------------------------------------------------- vectors

def doc_vectors(retriever: DenseRetriever, corpus: list[Doc], chunk: int = 50_000) -> np.ndarray:
    """Doc vectors from the dense retriever's cache, or encoded in chunks that
    are saved as they finish, so a stopped run resumes where it left off.
    The final file is the same one `lab search` would use for this corpus."""
    path = retriever._cache_path(corpus)
    if path is not None and path.exists():
        return np.load(path)
    parts_dir = path.with_suffix(".parts") if path is not None else None
    parts = []
    for i in range(0, len(corpus), chunk):
        part = parts_dir / f"{i:09d}.npy" if parts_dir else None
        if part is not None and part.exists():
            parts.append(np.load(part))
            continue
        print(f"encoding docs {i:,} to {min(i + chunk, len(corpus)):,} of {len(corpus):,}")
        emb = retriever.embedder.encode_docs([d.full_text for d in corpus[i:i + chunk]])
        if part is not None:
            part.parent.mkdir(parents=True, exist_ok=True)
            np.save(part, emb)
        parts.append(emb)
    emb = np.concatenate(parts)
    if path is not None:
        np.save(path, emb)
        for p in sorted(parts_dir.glob("*.npy")):
            p.unlink()
        parts_dir.rmdir()
    return emb


def encode_queries_timed(embedder: Embedder, queries: list[str]) -> tuple[np.ndarray, list[float]]:
    """One query at a time, as a user would send them; returns vectors and ms per query."""
    vecs, ms = [], []
    for q in queries:
        t = time.perf_counter()
        vecs.append(embedder.encode_queries([q])[0])
        ms.append((time.perf_counter() - t) * 1000)
    return np.stack(vecs).astype(np.float32), ms


# ---------------------------------------------------------------- measuring

def timed_search(index: faiss.Index, qvecs: np.ndarray, k: int, repeats: int):
    """Top-k ids per query (from the first pass) and every per-query latency in ms."""
    ids = np.empty((len(qvecs), k), dtype=np.int64)
    ms: list[float] = []
    for r in range(repeats):
        for i in range(len(qvecs)):
            t = time.perf_counter()
            _, idx = index.search(qvecs[i:i + 1], k)
            ms.append((time.perf_counter() - t) * 1000)
            if r == 0:
                ids[i] = idx[0]
    return ids, ms


def recall_vs_exact(ann: np.ndarray, exact: np.ndarray, k: int) -> np.ndarray:
    """Per query: share of the exact top k that the approximate top k also holds."""
    return np.array([len(set(a[:k]) & set(e[:k])) / k for a, e in zip(ann, exact)])


def latency_stats(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms)
    return {"mean_ms": round(float(a.mean()), 4), "p50_ms": round(float(np.percentile(a, 50)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4), "p99_ms": round(float(np.percentile(a, 99)), 4),
            "qps": round(1000 / float(a.mean()), 1)}


def index_size_mb(index: faiss.Index) -> float:
    """Size of the index written to disk (does not copy it in memory)."""
    with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as f:
        path = f.name
    try:
        faiss.write_index(index, path)
        return round(os.path.getsize(path) / 2**20, 1)
    finally:
        os.unlink(path)


def expand(spec: dict[str, Any]) -> list[tuple[dict[str, Any], list[int]]]:
    """One index spec with list values -> (build params, query-knob values) per build.
    The query knob (ef_search / nprobe) is swept on each built index, not rebuilt."""
    spec = dict(spec)
    kind = spec["index"]
    knob = QUERY_KNOB[kind]
    values = spec.pop(knob)
    values = values if isinstance(values, list) else [values]
    keys = [k for k in spec if k != "index"]
    grids = [spec[k] if isinstance(spec[k], list) else [spec[k]] for k in keys]
    return [({"index": kind, **dict(zip(keys, combo))}, values) for combo in itertools.product(*grids)]


# ---------------------------------------------------------------- the run

def run_index_bench(cfg: dict[str, Any], tiers: list[int | None] | None = None) -> Path:
    """Run the sweep a config describes; returns the path of the results CSV."""
    name, k = cfg["name"], cfg.get("k", 10)
    depth = max(k, 10)  # gold metrics look at the top 10
    repeats, threads = cfg.get("repeats", 3), cfg.get("threads", 1)
    build_threads = cfg.get("build_threads") or os.cpu_count()
    metrics = cfg.get("gold_metrics", ["recall@5", "ndcg@10"])

    data = load_data(cfg["dataset"])
    retriever = DenseRetriever(embedder=cfg.get("embedder"), store={"type": "numpy"},
                               cache_dir=cfg.get("cache_dir", str(CACHE)))
    vecs_all = doc_vectors(retriever, data.corpus)
    ids_all = [d.doc_id for d in data.corpus]
    qids = list(data.queries)
    qvecs, enc_ms = encode_queries_timed(retriever.embedder, [data.queries[q] for q in qids])
    enc = latency_stats(enc_ms)
    print(f"query encoding: mean {enc['mean_ms']:.1f} ms, p95 {enc['p95_ms']:.1f} ms")

    rows = []
    for tier in tiers or cfg.get("tiers") or [None]:
        n = min(tier or len(ids_all), len(ids_all))
        vecs, ids = vecs_all[:n], ids_all[:n]

        def row(setting: str, params: dict, index: faiss.Index, found: np.ndarray, ms: list[float],
                build_s: float | None, size_mb: float | None, rec: np.ndarray) -> dict:
            rankings = {q: [Hit(ids[j], float(depth - r)) for r, j in enumerate(found[i]) if j >= 0]
                        for i, q in enumerate(qids)}
            return {"name": name, "dataset": cfg["dataset"], "n_docs": n, "setting": setting, **params,
                    f"recall@{k}": round(float(rec.mean()), 4), f"recall@{k}_min": round(float(rec.min()), 2),
                    **score(rankings, data.labels, metrics), **latency_stats(ms),
                    "build_s": build_s, "size_mb": size_mb,
                    "index_class": type(index).__name__, "ntotal": index.ntotal,
                    "encode_mean_ms": enc["mean_ms"]}

        faiss.omp_set_num_threads(build_threads)
        exact = FaissStore(index="flat")
        t = time.perf_counter()
        exact.add(ids, vecs)
        build_s = round(time.perf_counter() - t, 2)
        faiss.omp_set_num_threads(threads)
        truth, ms = timed_search(exact.index_, qvecs, depth, repeats)
        rows.append(row("exact", {"index": "flat"}, exact.index_, truth, ms, build_s,
                        index_size_mb(exact.index_), np.ones(len(qids))))
        print(f"[{n:,} docs] exact: p50 {rows[-1]['p50_ms']:.3f} ms")

        for spec in cfg.get("indexes", []):
            for build, values in expand(spec):
                store = FaissStore(**build)
                faiss.omp_set_num_threads(build_threads)
                t = time.perf_counter()
                store.add(ids, vecs)
                build_s = round(time.perf_counter() - t, 2)
                size = index_size_mb(store.index_)
                faiss.omp_set_num_threads(threads)
                knob = QUERY_KNOB[build["index"]]
                for v in tqdm(values, desc=f"{n:,} docs {build}", leave=False):
                    store.set_search_param(v)
                    found, ms = timed_search(store.index_, qvecs, depth, repeats)
                    rec = recall_vs_exact(found, truth, k)
                    label = " ".join(f"{a}={b}" for a, b in {**build, knob: v}.items() if a != "index")
                    rows.append(row(f"{build['index']} {label}", {**build, knob: v}, store.index_,
                                    found, ms, build_s, size, rec))
                    r = rows[-1]
                    print(f"[{n:,} docs] {r['setting']}: recall@{k} {r[f'recall@{k}']:.4f}, "
                          f"p50 {r['p50_ms']:.3f} ms")
                del store

    df = pd.DataFrame(rows)
    out = TUNING / f"index_bench_{name}_{cfg['dataset']}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    return out


def index_bench_plot(csv: Path, k: int = 10) -> Path:
    """Recall@k against median latency, one panel per corpus size, one line per
    built index (its query knob grows along the line); exact search is a star."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv)
    tiers = sorted(df.n_docs.unique())
    fig, axes = plt.subplots(1, len(tiers), figsize=(5.5 * len(tiers), 4.2), squeeze=False)
    build_cols = [c for c in ("index", "hnsw_m", "ef_construction", "nlist") if c in df]
    for ax, n in zip(axes[0], tiers):
        d = df[df.n_docs == n]
        ex = d[d.setting == "exact"].iloc[0]
        for key, g in d[d.setting != "exact"].groupby(build_cols, dropna=False):
            g = g.sort_values("p50_ms")
            label = " ".join(f"{c}={v}" for c, v in zip(build_cols, key) if pd.notna(v) and c != "index")
            ax.plot(g.p50_ms, g[f"recall@{k}"], marker="o", ms=3, label=f"{key[0]} {label}".strip())
        ax.plot([ex.p50_ms], [1.0], marker="*", ms=14, color="black", linestyle="none", label="exact (flat)")
        ax.set_xscale("log")
        ax.set_xlabel("median search latency per query (ms, log scale)")
        ax.set_ylabel(f"recall@{k} vs exact search")
        ax.set_title(f"{int(n):,} docs")
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"{csv.stem}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
