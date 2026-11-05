"""Offline fusion: merge saved rankings instead of searching again.

`lab fuse configs/search/tuning/fusion.yaml` loads e.g. bm25.trec and
dense.trec for each dataset, runs every fusion setting in the grid per query,
and scores each one. No search runs, so trying every setting takes seconds. The
live path (`lab search` with a `fusion:` block) calls the same Fuser classes.

Every setting tried goes to results/tuning/<name>.csv, parameters as columns
(for plots). Only the best setting per method and dataset has its retrieved
docs saved.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from lab.common.datasets import load_data
from lab.common.paths import TUNING
from lab.search import rankings as rk
from lab.search.evaluate import score
from lab.search.registry import FUSERS



def expand_grid(grid: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """[{type: rrf, k: [10, 60]}] -> [{type: rrf, k: 10}, {type: rrf, k: 60}]."""
    settings = []
    for block in grid:
        keys = [k for k, v in block.items() if isinstance(v, list)]
        for values in itertools.product(*(block[k] for k in keys)):
            settings.append({**block, **dict(zip(keys, values))})
    return settings


def setting_name(s: dict[str, Any]) -> str:
    if s["type"] == "rrf":
        return f"rrf_k{s['k']}"
    if s["type"] == "convex":
        return f"convex_{s['norm']}_a{s['alpha']:.1f}"
    return "_".join(f"{k}{v}" for k, v in s.items())


def load_inputs(dataset: str, names: list[str], depth: int) -> dict[str, list[list]]:
    """query_id -> one ranked list per input, in input order."""
    loaded = [rk.load(rk.path_for(dataset, n))[0] for n in names]
    queries = sorted(set().union(*loaded))
    return {q: [r.get(q, [])[:depth] for r in loaded] for q in queries}


def run_tuning(cfg: dict[str, Any], datasets: list[str] | None = None) -> pd.DataFrame:
    settings = expand_grid(cfg["grid"])
    depth = cfg.get("depth", 1000)
    rows = []
    for ds in datasets or cfg["datasets"]:
        labels = load_data(ds).labels
        inputs = load_inputs(ds, cfg["inputs"], depth)
        best: dict[str, tuple[float, str, dict]] = {}
        for s in tqdm(settings, desc=f"fuse/{ds}"):
            fuser = FUSERS.build(s)
            fused = {q: fuser.fuse(lists, depth) for q, lists in inputs.items()}
            scores = score(fused, labels)
            name = setting_name(s)
            rows.append({"dataset": ds, "name": name, "method": s["type"],
                         "k": s.get("k"), "norm": s.get("norm"), "alpha": s.get("alpha"),
                         **scores})
            if scores["ndcg@10"] > best.get(s["type"], (-1.0,))[0]:
                best[s["type"]] = (scores["ndcg@10"], name, fused)
        for ndcg, name, fused in best.values():
            rk.save(rk.path_for(ds, name), fused, name,
                    meta={"name": name, "dataset": ds, "fused_from": cfg["inputs"],
                          "depth": depth, "ndcg@10": ndcg})
            print(f"  best {name} on {ds}: nDCG@10 {ndcg}")

    table = pd.DataFrame(rows)
    TUNING.mkdir(parents=True, exist_ok=True)
    out = TUNING / f"{cfg['name']}.csv"
    table.to_csv(out, index=False)
    print(f"wrote {out} ({len(table)} rows)")
    return table
