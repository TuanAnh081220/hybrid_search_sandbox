"""Score ranked lists against qrels (the human relevance labels).

Retrieval produces a run (query -> ranked doc ids); evaluation compares that
run with the qrels and turns it into numbers. Phase 2 adds a sibling module
(e.g. evaluation/qa.py) that scores generated answers instead.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ranx import Qrels, Run, evaluate

from hybrid_search.run_files import RunDict

METRICS = ["ndcg@10", "recall@100", "mrr@10"]


def score_run(run: RunDict, qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    ranx_run = Run({q: {h.doc_id: h.score for h in hits} for q, hits in run.items()})
    scores = evaluate(Qrels(qrels), ranx_run, METRICS, make_comparable=True)
    return {m: round(float(scores[m]), 4) for m in METRICS}


def update_results(rows: list[dict], path: Path = Path("results.csv")) -> pd.DataFrame:
    """Upsert rows keyed by (dataset, run) so scoring one run keeps the others."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(["dataset", "run"]).index.isin(new.set_index(["dataset", "run"]).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["dataset", "ndcg@10"], ascending=[True, False])
    new.to_csv(path, index=False)
    return new
