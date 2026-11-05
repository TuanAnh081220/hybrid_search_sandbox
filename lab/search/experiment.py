"""One search experiment: config -> rankings -> scores.

For each dataset: build the searcher the config describes, index the corpus,
search every test query (timed one at a time, as a user would see it), save
the rankings, score them, and upsert the row into results/scores.csv.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

from tqdm import tqdm

from lab.common.datasets import load_beir
from lab.search import rankings as rk
from lab.search.evaluate import save_scores, score
from lab.search.searcher import build_searcher


def run_experiment(cfg: dict[str, Any], datasets: list[str] | None = None,
                   evaluate: bool = True) -> list[dict]:
    name = cfg["name"]
    top_k = cfg.get("top_k", 1000)

    rows = []
    for ds in datasets or cfg["datasets"]:
        data = load_beir(ds)
        searcher = build_searcher(cfg)

        t0 = time.perf_counter()
        for r in searcher.retrievers:
            r.index(data.corpus)
        searcher.reranker.index(data.corpus)
        index_s = time.perf_counter() - t0

        rankings, lat_ms = {}, []
        for qid, q in tqdm(data.queries.items(), desc=f"{name}/{ds}"):
            t = time.perf_counter()
            rankings[qid] = searcher.search(q, top_k)
            lat_ms.append((time.perf_counter() - t) * 1000)

        latency = round(statistics.mean(lat_ms), 2)
        path = rk.path_for(ds, name)
        rk.save(path, rankings, name, meta={
            "name": name, "dataset": ds, "config": cfg, "top_k": top_k,
            "n_queries": len(rankings), "index_seconds": round(index_s, 2),
            "latency_ms_mean": latency,
            "latency_ms_p95": round(sorted(lat_ms)[int(0.95 * (len(lat_ms) - 1))], 2),
        })
        print(f"saved {path} ({len(rankings)} queries, index {index_s:.1f}s, {latency:.1f} ms/query)")

        if evaluate:
            scores = score(rankings, data.labels)
            rows.append({"dataset": ds, "name": name, **scores, "latency_ms": latency})
            print(f"  {scores}")

    if rows:
        save_scores(rows)
    return rows
