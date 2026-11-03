"""Load a BEIR dataset (corpus, test queries, relevance labels) from the
Hugging Face hub."""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset

from lab.common.types import Doc


@dataclass
class BeirData:
    name: str
    corpus: list[Doc]
    queries: dict[str, str]                # query_id -> query text (test split only)
    # query_id -> {doc_id: graded relevance}, the human judgments.
    # Called "qrels" in IR papers and on the hub.
    labels: dict[str, dict[str, int]]


def load_beir(name: str, split: str = "test") -> BeirData:
    corpus_ds = load_dataset(f"BeIR/{name}", "corpus")["corpus"]
    queries_ds = load_dataset(f"BeIR/{name}", "queries")["queries"]
    labels_ds = load_dataset(f"BeIR/{name}-qrels")[split]

    # Ids are ints in some datasets (SciFact), strings in others; normalize to str.
    labels: dict[str, dict[str, int]] = {}
    for row in labels_ds:
        labels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    corpus = [Doc(str(r["_id"]), r["title"] or "", r["text"] or "") for r in corpus_ds]
    # Keep only the queries that have judgments in this split.
    queries = {str(r["_id"]): r["text"] for r in queries_ds if str(r["_id"]) in labels}
    return BeirData(name, corpus, queries, labels)
