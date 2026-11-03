"""Re-score saved run files -> results.csv, without searching again.

    uv run hs-evaluate                              # every run under runs/
    uv run hs-evaluate runs/scifact/bm25.trec

hs-retrieve already scores what it writes. Use this after changing a metric,
or for run files made outside hs-retrieve (e.g. fused offline from cached runs).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_search.data.beir import load_beir
from hybrid_search.evaluation.retrieval import score_run, update_results
from hybrid_search.run_files import read_meta, read_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results.csv"))
    args = ap.parse_args()

    paths = args.runs or sorted(Path("runs").glob("*/*.trec"))
    qrels: dict[str, dict] = {}
    rows = []
    for p in paths:
        ds = p.parent.name
        if ds not in qrels:
            qrels[ds] = load_beir(ds).qrels
        meta = read_meta(p.with_suffix(".json"))
        rows.append({
            "dataset": ds, "run": p.stem,
            **score_run(read_run(p), qrels[ds]),
            "latency_ms": meta.get("latency_ms_mean"),
        })

    table = update_results(rows, args.out)
    for ds, df in table.groupby("dataset"):
        print(f"\n== {ds} ==")
        print(df.drop(columns="dataset").to_string(index=False))


if __name__ == "__main__":
    main()
