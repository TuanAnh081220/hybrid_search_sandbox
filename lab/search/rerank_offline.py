"""Offline reranking: rerank saved first-stage results instead of searching again.

`lab rerank configs/search/tuning/rerank_minilm.yaml` reads each saved ranking,
scores its top documents once, and builds every depth from those scores: the
scores for the top 100 already contain the top 20 and top 50.

Scores go to cache/, one file per (model, dataset), keyed by (query, document).
First stages that return the same document share its score, and a stopped run
resumes where it left off.

Scoring in big batches hides what a user would wait for, so each depth is also
timed live, one query at a time, into results/tuning/rerank_timing.csv.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from lab.common.datasets import load_beir
from lab.common.paths import CACHE, TUNING
from lab.search import rankings as rk
from lab.search.evaluate import save_scores, score
from lab.search.registry import RERANKERS
from lab.search.rerankers.cross_encoder import CrossEncoderReranker, reorder

TIMING_CSV = TUNING / "rerank_timing.csv"
FLUSH_EVERY = 2048  # pairs scored between writes to the cache

ScoreCache = dict[tuple[str, str], float]


def cache_path(model: str, max_length: int, dataset: str) -> Path:
    return CACHE / f"ce__{model.replace('/', '__')}__len{max_length}__{dataset}.tsv"


def load_cache(path: Path) -> ScoreCache:
    """Read saved scores. A last line with no newline was cut off by a crash:
    its number may be incomplete, so remove it and score that pair again."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    cache: ScoreCache = {}
    for line in raw.decode().splitlines():
        q, d, s = line.split("\t")
        cache[q, d] = float(s)
    return cache


def score_missing(reranker: CrossEncoderReranker, queries: dict[str, str],
                  wanted: list[tuple[str, str]], cache: ScoreCache, path: Path) -> None:
    """Score every (query id, doc id) pair not in the cache yet, appending to `path`."""
    missing = list(dict.fromkeys(p for p in wanted if p not in cache))
    print(f"  {len(missing)} pairs to score, {len(set(wanted)) - len(missing)} already cached")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f, tqdm(total=len(missing), desc="pairs", unit="pair") as bar:
        for start in range(0, len(missing), FLUSH_EVERY):
            chunk = missing[start:start + FLUSH_EVERY]
            scores = reranker.score_pairs([(queries[q], d) for q, d in chunk])
            for (q, d), s in zip(chunk, scores):
                cache[q, d] = float(s)
                f.write(f"{q}\t{d}\t{float(s)!r}\n")
            f.flush()
            bar.update(len(chunk))


def build_depth(first_stage: rk.Rankings, cache: ScoreCache, depth: int, top_k: int) -> rk.Rankings:
    """The ranking a live reranker at this depth would give, from cached scores."""
    return {q: reorder(hits, [cache[q, h.doc_id] for h in hits[:depth]], depth, top_k)
            for q, hits in first_stage.items()}


@contextmanager
def _on_device(reranker: CrossEncoderReranker, device: str | None) -> Iterator[None]:
    if device is None:
        yield
        return
    before = reranker.model.device
    reranker.model.to(device)
    try:
        yield
    finally:
        reranker.model.to(before)


def time_depths(reranker: CrossEncoderReranker, queries: dict[str, str], first_stage: rk.Rankings,
                depths: list[int], n_queries: int, top_k: int,
                device: str | None = None) -> list[dict[str, Any]]:
    """Rerank a fixed sample of queries one at a time, as a user would see it."""
    qids = sorted(q for q in first_stage if q in queries)
    sample = random.Random(0).sample(qids, min(n_queries, len(qids)))
    rows = []
    depth_before = reranker.depth
    with _on_device(reranker, device):
        for depth in depths:
            reranker.depth = depth
            reranker.rerank(queries[sample[0]], first_stage[sample[0]], top_k)  # warm up
            lat_ms = []
            for q in sample:
                t = time.perf_counter()
                reranker.rerank(queries[q], first_stage[q], top_k)
                lat_ms.append((time.perf_counter() - t) * 1000)
            rows.append({
                "depth": depth, "device": str(reranker.model.device).split(":")[0],
                "n_queries": len(sample), "ms_mean": round(statistics.mean(lat_ms), 2),
                "ms_p95": round(sorted(lat_ms)[int(0.95 * (len(lat_ms) - 1))], 2),
            })
            print(f"  timing d{depth} {rows[-1]['device']}: {rows[-1]['ms_mean']} ms mean, "
                  f"{rows[-1]['ms_p95']} ms p95")
    reranker.depth = depth_before
    return rows


def save_timing(rows: list[dict[str, Any]], path: Path = TIMING_CSV) -> None:
    """Upsert keyed by (dataset, tag, depth, device), keeping other runs' timings."""
    new = pd.DataFrame(rows)
    keys = ["dataset", "tag", "depth", "device"]
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(keys).index.isin(new.set_index(keys).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(keys).to_csv(path, index=False)


def run_rerank(cfg: dict[str, Any], datasets: list[str] | None = None) -> list[dict]:
    tag, depths = cfg["tag"], cfg["depths"]
    top_k = cfg.get("top_k", 1000)
    timing = cfg.get("timing", {})
    reranker_cfg = dict(cfg["reranker"])
    reranker: CrossEncoderReranker = RERANKERS.build(reranker_cfg)

    rows = []
    for ds in datasets or cfg["datasets"]:
        print(f"== {cfg['name']} on {ds} ==")
        data = load_beir(ds)
        reranker.index(data.corpus)
        loaded = {name: rk.load(rk.path_for(ds, name)) for name in cfg["inputs"]}

        path = cache_path(reranker.model_name, reranker.max_length, ds)
        cache = load_cache(path)
        wanted = [(q, h.doc_id) for first_stage, _ in loaded.values()
                  for q, hits in first_stage.items() for h in hits[:max(depths)]]
        t0 = time.perf_counter()
        score_missing(reranker, data.queries, wanted, cache, path)
        print(f"  scoring took {time.perf_counter() - t0:.0f}s")

        # Timed on one first stage: the cost depends on the documents' length,
        # which does not change much between first stages.
        timed_on = timing.get("input", cfg["inputs"][-1])
        timed = time_depths(reranker, data.queries, loaded[timed_on][0], depths,
                            timing.get("queries", 50), top_k)
        cpu = timing.get("cpu_depth")
        if cpu is not None:
            timed += time_depths(reranker, data.queries, loaded[timed_on][0], [cpu],
                                 timing.get("queries", 50), top_k, device="cpu")
        save_timing([{"dataset": ds, "tag": tag, "model": reranker.model_name, **t} for t in timed])
        default_device = timed[0]["device"]
        ms = {t["depth"]: t for t in timed if t["device"] == default_device}

        for name, (first_stage, meta) in loaded.items():
            for depth in depths:
                ranked = build_depth(first_stage, cache, depth, top_k)
                row_name = f"{name}+{tag}_d{depth}"
                latency = round(meta["latency_ms_mean"] + ms[depth]["ms_mean"], 2)
                rk.save(rk.path_for(ds, row_name), ranked, row_name, meta={
                    "name": row_name, "dataset": ds, "reranked_from": name,
                    "reranker": reranker_cfg, "depth": depth, "top_k": top_k,
                    "n_queries": len(ranked), "latency_ms_mean": latency,
                    "rerank_ms_mean": ms[depth]["ms_mean"], "rerank_ms_p95": ms[depth]["ms_p95"],
                })
                scores = score(ranked, data.labels)
                rows.append({"dataset": ds, "name": row_name, **scores, "latency_ms": latency})
                print(f"  {row_name}: {scores} {latency} ms/query")
    save_scores(rows)
    return rows
