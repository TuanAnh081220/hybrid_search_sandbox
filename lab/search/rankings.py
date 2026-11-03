"""Rankings: for each query, the ranked doc ids a searcher returned.

Saved one file per (dataset, config) as results/retrieved/<dataset>/<name>.trec,
in the standard TREC format (IR papers call this a "run file"):

    query_id Q0 doc_id rank score name

plus <name>.json with the config and timings. Saving rankings lets fusion and
reranking reuse first-stage results instead of searching again.
"""

from __future__ import annotations

import json
from pathlib import Path

from lab.common.paths import RETRIEVED
from lab.common.types import Hit

Rankings = dict[str, list[Hit]]  # query_id -> ranked hits

ROOT = RETRIEVED


def path_for(dataset: str, name: str) -> Path:
    return ROOT / dataset / f"{name}.trec"


def save(path: Path, rankings: Rankings, name: str, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for qid, hits in rankings.items():
            for rank, h in enumerate(hits, 1):
                f.write(f"{qid} Q0 {h.doc_id} {rank} {h.score:.6f} {name}\n")
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load(path: Path) -> tuple[Rankings, dict]:
    rankings: Rankings = {}
    with path.open() as f:
        for line in f:
            qid, _, doc_id, _, score, _ = line.split()
            rankings.setdefault(qid, []).append(Hit(doc_id, float(score)))
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return rankings, meta
