"""TREC run files: one line per (query, doc) as `qid Q0 doc_id rank score tag`.

Caching runs lets fusion and reranking read first-stage results from disk
instead of searching again.
"""
from __future__ import annotations

import json
from pathlib import Path

from hybrid_search.models import Hit

RunDict = dict[str, list[Hit]]  # query_id -> ranked hits


def write_run(path: Path, run: RunDict, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for qid, hits in run.items():
            for rank, h in enumerate(hits, 1):
                f.write(f"{qid} Q0 {h.doc_id} {rank} {h.score:.6f} {tag}\n")


def read_run(path: Path) -> RunDict:
    run: RunDict = {}
    with path.open() as f:
        for line in f:
            qid, _, doc_id, _, score, _ = line.split()
            run.setdefault(qid, []).append(Hit(doc_id, float(score)))
    return run


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2))


def read_meta(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}
