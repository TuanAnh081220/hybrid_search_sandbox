"""Plots from tuning results and scores, written to results/plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from lab.common.paths import PLOTS, SCORES_CSV, TUNING  # noqa: E402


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


# Fixed order, so a first stage keeps its color in every figure.
FIRST_STAGES = {"bm25": ("BM25", "#2a78d6"), "dense": ("Dense", "#eb6834"),
                "hybrid_rrf": ("Hybrid RRF", "#1baf7a"), "hybrid_convex": ("Hybrid convex", "#eda100")}


def rerank_time_plots(scores_csv: Path = SCORES_CSV) -> list[Path]:
    """nDCG@10 against total time per query: one line per first stage, from no
    reranker through each MiniLM depth, with any other model as its own marks."""
    df = pd.read_csv(scores_csv)
    parts = df.name.str.extract(r"^(?P<first>[^+]+)(?:\+(?P<tag>[a-z0-9]+)_d(?P<depth>\d+))?$")
    df = df.join(parts)
    df = df[df["first"].isin(FIRST_STAGES)]
    df["depth"] = pd.to_numeric(df.depth).fillna(0).astype(int)
    PLOTS.mkdir(parents=True, exist_ok=True)
    paths = []
    for ds, d in df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for first, (label, color) in FIRST_STAGES.items():
            g = d[(d["first"] == first) & (d.tag.isna() | (d.tag == "minilm"))].sort_values("depth")
            ax.plot(g.latency_ms, g["ndcg@10"], marker="o", markersize=7, linewidth=2,
                    color=color, label=f"{label} + MiniLM")
            base = g[g.depth == 0].iloc[0]
            ax.annotate(f"{label} alone", (base.latency_ms, base["ndcg@10"]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8, color="#555555")
            # Each depth takes about the same time on every line, so label it once, at the bottom.
            if first == "bm25":
                for row in g[g.depth > 0].itertuples():
                    ax.annotate(f"depth {row.depth}" if row.depth == 20 else str(row.depth), (row.latency_ms, 0.02), ha="center", fontsize=8,
                                xycoords=ax.get_xaxis_transform(), color="#555555")
            other = d[(d["first"] == first) & d.tag.notna() & (d.tag != "minilm")]
            for tag, o in other.groupby("tag"):
                ax.scatter(o.latency_ms, o["ndcg@10"], marker="D", s=70, color=color,
                           edgecolors="#222222", zorder=3, label=f"{label} + {tag}")
                for row in o.itertuples():
                    ax.annotate(f"depth {row.depth}", (row.latency_ms, row._3), xytext=(0, 8),
                                textcoords="offset points", ha="center", fontsize=8, color="#555555")
        ax.set_xscale("log")
        ax.set_xlabel("ms per query, first stage + reranker (log scale)")
        ax.set_ylabel("nDCG@10")
        ax.set_title(f"Is reranking worth the wait? {ds}")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.08, y=0.12)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout()
        path = PLOTS / f"rerank_time_{ds}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
