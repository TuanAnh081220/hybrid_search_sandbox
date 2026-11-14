"""Compare saved runs question by question (no LLM calls):

    uv run python -m lab.agents.compare ircot_hybrid react_hybrid single_rag

Prints run A minus run B on F1, in points, with a paired 95% bootstrap range,
overall and by question type. A range that includes 0 means the difference could
be noise on this many questions. With `--metric em` it also prints a sign test:
questions A gets right and B wrong vs the reverse, and the two-sided chance of a
split at least that uneven if each were a coin flip.

Runs on the mini and the pooled corpus answer the same questions with the same
golds, so they compare directly: `--dataset hotpotqa-mini` reads the golds for both.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from lab.agents.evaluate import per_question
from lab.agents.experiment import read_traces
from lab.common.datasets import load_data
from lab.common.paths import TRACES


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b and its 95% range, resampling questions (both runs keep their pairing)."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(diffs), size=(n, len(diffs)))
    means = diffs[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(low), float(high)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test (p = 0.5) on the questions where the runs differ."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def em_wins(run_a: str, run_b: str, data) -> tuple[int, int, float]:
    """(A right and B wrong, A wrong and B right, sign-test p) on exact match."""
    ta, tb = read_traces(TRACES / f"{run_a}.jsonl"), read_traces(TRACES / f"{run_b}.jsonl")
    a = {q: per_question(ta[q], data)["em"] for q in set(ta) & set(tb)}
    b = {q: per_question(tb[q], data)["em"] for q in a}
    wins = sum(a[q] > b[q] for q in a)
    losses = sum(a[q] < b[q] for q in a)
    return wins, losses, sign_test(wins, losses)


def compare(run_a: str, run_b: str, data, metric: str = "f1") -> list[tuple[str, int, float, float, float]]:
    ta, tb = read_traces(TRACES / f"{run_a}.jsonl"), read_traces(TRACES / f"{run_b}.jsonl")
    qids = sorted(set(ta) & set(tb))
    rows = []
    for kind in ("all", "bridge", "comparison"):
        sub = [q for q in qids if kind == "all" or data.types[q] == kind]
        a = [per_question(ta[q], data)[metric] for q in sub]
        b = [per_question(tb[q], data)[metric] for q in sub]
        rows.append((kind, len(sub), *paired_bootstrap(a, b)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="run A, e.g. ircot_hybrid")
    ap.add_argument("others", nargs="+", help="runs to compare A against")
    ap.add_argument("--dataset", default="hotpotqa-mini")
    ap.add_argument("--metric", default="f1", choices=["em", "f1", "lenient"])
    args = ap.parse_args()
    data = load_data(args.dataset)
    for other in args.others:
        print(f"{args.run} - {other} ({args.metric}, points):")
        for kind, n, mean, low, high in compare(args.run, other, data, args.metric):
            print(f"  {kind:<11} n={n:<4} {100 * mean:+6.1f}   95% range {100 * low:+6.1f} to {100 * high:+6.1f}")
        if args.metric == "em":
            wins, losses, p = em_wins(args.run, other, data)
            print(f"  sign test   {wins} won, {losses} lost, p = {p:.2f}")


if __name__ == "__main__":
    main()
