"""The `lab` command. `lab --help` lists every subcommand.

    uv run lab search configs/search/dense.yaml        # search + score
    uv run lab search configs/search/bm25.yaml --datasets scifact
    uv run lab score                                   # re-score saved results
    uv run lab fuse configs/search/tuning/fusion.yaml  # try every fusion setting on saved results
    uv run lab rerank configs/search/tuning/rerank_minilm.yaml  # rerank saved results at each depth
    uv run lab plot fusion                             # nDCG@10 vs alpha plots
    uv run lab plot rerank                             # nDCG@10 vs time plots
    uv run lab agent configs/agents/react_hybrid.yaml --limit 10   # phase 2 agents
    uv run lab index configs/search/index/hotpot_hnsw.yaml          # exact vs approximate index sweep

Outputs go under results/ (see lab/common/paths.py).

Each subcommand only parses arguments and calls into its module, so phase 3
adds `lab serve` here without new logic in this file.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import yaml

# ranx ships LaTeX strings that trigger SyntaxWarnings on import; they are noise.
warnings.filterwarnings("ignore", category=SyntaxWarning)


def _search(args: argparse.Namespace) -> None:
    from lab.search.experiment import run_experiment

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_experiment(cfg, datasets=args.datasets, evaluate=not args.no_score)


def _score(args: argparse.Namespace) -> None:
    from lab.search.evaluate import rescore

    table = rescore(args.rankings or None)
    for ds, df in table.groupby("dataset"):
        print(f"\n== {ds} ==")
        print(df.drop(columns="dataset").to_string(index=False))


def _fuse(args: argparse.Namespace) -> None:
    from lab.search.fusion.offline import run_tuning

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_tuning(cfg, datasets=args.datasets)


def _rerank(args: argparse.Namespace) -> None:
    from lab.search.rerank_offline import run_rerank

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_rerank(cfg, datasets=args.datasets)


def _plot(args: argparse.Namespace) -> None:
    from lab.search.plots import fusion_alpha_plots, rerank_time_plots

    for path in {"fusion": fusion_alpha_plots, "rerank": rerank_time_plots}[args.what]():
        print(f"wrote {path}")


def _agent(args: argparse.Namespace) -> None:
    from lab.agents.experiment import run_agent_experiment

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_agent_experiment(cfg, limit=args.limit, workers=args.workers, rescore=args.rescore)


def _index(args: argparse.Namespace) -> None:
    from lab.search.index_bench import index_bench_plot, run_index_bench

    cfg = yaml.safe_load(Path(args.config).read_text())
    tiers = [None if t == "all" else int(t) for t in args.tiers] if args.tiers else None
    if args.dataset:
        cfg["dataset"] = args.dataset
    csv = run_index_bench(cfg, tiers=tiers)
    print(f"wrote {index_bench_plot(csv, cfg.get('k', 10))}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="lab", description="Hybrid search, agents and inference sandbox.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("search", help="run a search config on its datasets, save what it retrieved, score it")
    p.add_argument("config", help="e.g. configs/search/dense.yaml")
    p.add_argument("--datasets", nargs="+", help="override the config's dataset list")
    p.add_argument("--no-score", action="store_true", help="only save what was retrieved")
    p.set_defaults(func=_search)

    p = sub.add_parser("score", help="re-score saved results into results/scores.csv, no searching")
    p.add_argument("rankings", nargs="*", type=Path, help="files under results/retrieved/ (default: all)")
    p.set_defaults(func=_score)

    p = sub.add_parser("fuse", help="try every fusion setting in a tuning config on saved results, no searching")
    p.add_argument("config", help="e.g. configs/search/tuning/fusion.yaml")
    p.add_argument("--datasets", nargs="+", help="override the config's dataset list")
    p.set_defaults(func=_fuse)

    p = sub.add_parser("rerank", help="rerank saved results at every depth in a config, no searching")
    p.add_argument("config", help="e.g. configs/search/tuning/rerank_minilm.yaml")
    p.add_argument("--datasets", nargs="+", help="override the config's dataset list")
    p.set_defaults(func=_rerank)

    p = sub.add_parser("plot", help="draw plots from tuning results into results/plots/")
    p.add_argument("what", choices=["fusion", "rerank"])
    p.set_defaults(func=_plot)

    p = sub.add_parser("agent", help="answer the config's questions with an agent, save traces, score answers")
    p.add_argument("config", help="e.g. configs/agents/react_hybrid.yaml")
    p.add_argument("--limit", type=int, help="only the first N questions (a trial run, saved as <name>_nN)")
    p.add_argument("--workers", type=int, default=4, help="questions answered in parallel (default 4)")
    p.add_argument("--rescore", action="store_true", help="re-score saved traces, no LLM calls")
    p.set_defaults(func=_agent)

    p = sub.add_parser("index", help="sweep vector-index settings against exact search: recall, latency, size")
    p.add_argument("config", help="e.g. configs/search/index/hotpot_hnsw.yaml")
    p.add_argument("--tiers", nargs="+", help="override the corpus sizes, e.g. 66581 200000 all")
    p.add_argument("--dataset", help="override the config's dataset, e.g. hotpotqa-pooled")
    p.set_defaults(func=_index)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
