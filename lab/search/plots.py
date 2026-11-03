"""Plots from tuning results, written to results/plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from lab.common.paths import PLOTS, TUNING  # noqa: E402


def fusion_alpha_plots(tuning_csv: Path = TUNING / "fusion.csv") -> list[Path]:
    """nDCG@10 against alpha for convex fusion, one line per normalization,
    with RRF (k = 60) as a dashed line. alpha = 0 is pure BM25, 1 is pure dense."""
    df = pd.read_csv(tuning_csv)
    PLOTS.mkdir(parents=True, exist_ok=True)
    paths = []
    for ds, d in df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(6, 4))
        for norm, g in d[d.method == "convex"].groupby("norm"):
            g = g.sort_values("alpha")
            ax.plot(g.alpha, g["ndcg@10"], marker="o", label=f"convex, {norm}")
        rrf = d[(d.method == "rrf") & (d.k == 60)]["ndcg@10"]
        if len(rrf):
            ax.axhline(rrf.iloc[0], linestyle="--", color="gray", label="RRF, k = 60")
        ax.set_xlabel("alpha (weight on dense; 0 = BM25 only, 1 = dense only)")
        ax.set_ylabel("nDCG@10")
        ax.set_title(f"Convex fusion vs alpha: {ds}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = PLOTS / f"fusion_alpha_{ds}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
