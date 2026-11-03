"""Config -> run file -> scores.

    uv run hs-retrieve configs/bm25.yaml
    uv run hs-retrieve configs/dense.yaml --datasets scifact

For each dataset: build the pipeline the config describes, index the corpus,
search every test query (timed one at a time, as a user would see it), save
the ranked lists to runs/<dataset>/<name>.trec, then score that run and
upsert the row into results.csv.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from hybrid_search.data.beir import load_beir
from hybrid_search.evaluation.retrieval import score_run, update_results
from hybrid_search.pipeline import build_pipeline
from hybrid_search.run_files import write_meta, write_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--datasets", nargs="+", help="override the config's dataset list")
    ap.add_argument("--no-eval", action="store_true", help="only write the run file")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    name = cfg["name"]
    k = cfg.get("k", 1000)

    rows = []
    for ds in args.datasets or cfg["datasets"]:
        data = load_beir(ds)
        pipe = build_pipeline(cfg)

        t0 = time.perf_counter()
        for r in pipe.retrievers:
            r.index(data.corpus)
        index_s = time.perf_counter() - t0

        run, lat_ms = {}, []
        for qid, q in tqdm(data.queries.items(), desc=f"{name}/{ds}"):
            t = time.perf_counter()
            run[qid] = pipe.search(q, k)
            lat_ms.append((time.perf_counter() - t) * 1000)

        out = Path("runs") / ds / f"{name}.trec"
        latency = round(statistics.mean(lat_ms), 2)
        write_run(out, run, tag=name)
        write_meta(out.with_suffix(".json"), {
            "name": name, "dataset": ds, "config": cfg, "k": k,
            "n_queries": len(run), "index_seconds": round(index_s, 2),
            "latency_ms_mean": latency,
            "latency_ms_p95": round(sorted(lat_ms)[int(0.95 * (len(lat_ms) - 1))], 2),
        })
        print(f"wrote {out} ({len(run)} queries, index {index_s:.1f}s, {latency:.1f} ms/query)")

        if not args.no_eval:
            scores = score_run(run, data.qrels)
            rows.append({"dataset": ds, "run": name, **scores, "latency_ms": latency})
            print(f"  {scores}")

    if rows:
        update_results(rows)


if __name__ == "__main__":
    main()
