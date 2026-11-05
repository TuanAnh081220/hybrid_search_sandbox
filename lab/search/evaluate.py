"""Score rankings against the relevance labels.

Search produces rankings (what the system returned); evaluation compares them
with the labels (what humans judged relevant) and turns that into numbers:

  nDCG@10     are the relevant docs near the top of the first 10? (headline)
  Recall@100  what share of relevant docs appear in the top 100? Caps what a
              reranker over the top 100 can reach.
  MRR@10      how high is the first relevant doc?

A config can pick other metrics with `metrics:` (HotpotQA uses Recall@2/5/10:
did search find both gold paragraphs?).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ranx import Qrels, Run, evaluate

from lab.common.datasets import load_data
from lab.common.paths import SCORES_CSV
from lab.search import rankings as rk

METRICS = ["ndcg@10", "recall@100", "mrr@10"]


def score(rankings: rk.Rankings, labels: dict[str, dict[str, int]],
          metrics: list[str] | None = None) -> dict[str, float]:
    metrics = metrics or METRICS
    run = Run({q: {h.doc_id: h.score for h in hits} for q, hits in rankings.items()})
    result = evaluate(Qrels(labels), run, metrics, make_comparable=True)
    if len(metrics) == 1:  # ranx returns a bare float for a single metric
        result = {metrics[0]: result}
    return {m: round(float(result[m]), 4) for m in metrics}


def save_scores(rows: list[dict], path: Path = SCORES_CSV) -> pd.DataFrame:
    """Upsert rows keyed by (dataset, name) so scoring one config keeps the others."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(["dataset", "name"]).index.isin(new.set_index(["dataset", "name"]).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = new.sort_values(["dataset", "ndcg@10"], ascending=[True, False])
    new.to_csv(path, index=False)
    return new


def rescore(paths: list[Path] | None = None) -> pd.DataFrame:
    """Score saved ranking files without searching again."""
    explicit = bool(paths)
    paths = paths or sorted(rk.ROOT.glob("*/*.trec"))
    labels: dict[str, dict] = {}
    rows = []
    for p in paths:
        ds = p.parent.name
        rankings, meta = rk.load(p)
        # Tuning winners (from `lab fuse`) are scored in results/tuning/, not
        # the headline table, unless asked for by path.
        if "fused_from" in meta and not explicit:
            continue
        if ds not in labels:
            labels[ds] = load_data(ds).labels
        metrics = meta.get("config", {}).get("metrics")
        rows.append({"dataset": ds, "name": p.stem, **score(rankings, labels[ds], metrics),
                     "latency_ms": meta.get("latency_ms_mean")})
    return save_scores(rows)
