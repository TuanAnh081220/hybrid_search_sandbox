"""Run files -> results.csv.

    uv run python evaluate.py                    # every run under runs/
    uv run python evaluate.py runs/scifact/bm25.trec

Scores each run against the BEIR test qrels with ranx and rewrites
results.csv (one row per dataset x run), then prints a table per dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ranx import Qrels, Run, evaluate

from hybrid_search.data.load_beir import load_beir
from hybrid_search.runio import read_meta, read_run

METRICS = ["ndcg@10", "recall@100", "mrr@10"]


def score_run(path: Path, qrels: Qrels) -> dict:
    run = read_run(path)
    ranx_run = Run({q: {h.doc_id: h.score for h in hits} for q, hits in run.items()})
    scores = evaluate(qrels, ranx_run, METRICS, make_comparable=True)
    meta = read_meta(path.with_suffix(".json"))
    return {
        "dataset": path.parent.name, "run": path.stem,
        **{m: round(float(scores[m]), 4) for m in METRICS},
        "latency_ms": meta.get("latency_ms_mean"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results.csv"))
    args = ap.parse_args()

    paths = args.runs or sorted(Path("runs").glob("*/*.trec"))
    qrels_cache: dict[str, Qrels] = {}
    rows = []
    for p in paths:
        ds = p.parent.name
        if ds not in qrels_cache:
            qrels_cache[ds] = Qrels(load_beir(ds).qrels)
        rows.append(score_run(p, qrels_cache[ds]))

    new = pd.DataFrame(rows)
    # Merge with existing results so evaluating one run keeps the others.
    if args.out.exists():
        old = pd.read_csv(args.out)
        keep = ~old.set_index(["dataset", "run"]).index.isin(new.set_index(["dataset", "run"]).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["dataset", "ndcg@10"], ascending=[True, False])
    new.to_csv(args.out, index=False)

    for ds, df in new.groupby("dataset"):
        print(f"\n== {ds} ==")
        print(df.drop(columns="dataset").to_string(index=False))


if __name__ == "__main__":
    main()
