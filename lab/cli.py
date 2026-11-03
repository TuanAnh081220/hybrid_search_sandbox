"""The `lab` command. `lab --help` lists every subcommand.

    uv run lab search configs/search/dense.yaml        # search + score
    uv run lab search configs/search/bm25.yaml --datasets scifact
    uv run lab score                                   # re-score saved rankings

Each subcommand only parses arguments and calls into its module, so phase 2
adds `lab agent` and `lab serve` here without new logic in this file.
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


def main() -> None:
    ap = argparse.ArgumentParser(prog="lab", description="Hybrid search, agents and inference sandbox.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("search", help="run a search config on its datasets, save rankings, score them")
    p.add_argument("config", help="e.g. configs/search/dense.yaml")
    p.add_argument("--datasets", nargs="+", help="override the config's dataset list")
    p.add_argument("--no-score", action="store_true", help="only save rankings")
    p.set_defaults(func=_search)

    p = sub.add_parser("score", help="re-score saved rankings into scores.csv, no searching")
    p.add_argument("rankings", nargs="*", type=Path, help="ranking files (default: all under rankings/)")
    p.set_defaults(func=_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
