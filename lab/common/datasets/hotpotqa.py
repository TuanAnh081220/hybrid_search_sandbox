"""HotpotQA mini-corpus: two-step questions with answers, for phase 2.

BeIR/hotpotqa has the questions and labels but no answers, and a 5.2M
paragraph corpus. So we read the original release instead
(hotpotqa/hotpot_qa, "distractor" setting, dev split): every question comes
with its answer, a type (bridge or comparison), and 10 Wikipedia paragraphs,
2 of them "gold" (marked in `supporting_facts`) and 8 look-alike distractors.

We sample n questions with a fixed seed and pool their paragraphs into one
corpus (about 3k for 300 questions). Labels hold the 2 gold paragraphs, so
phase 1 search and scoring run on it unchanged.

The pooled variant keeps the same 300 questions but searches the paragraphs
of ALL 7,405 dev questions (about 66k): the gold paragraphs now compete with
~22 times more look-alikes, so search, and the agent's job, gets harder.

The scaled variants (`hotpotqa-200k`, `hotpotqa-all`) grow that corpus further
with paragraphs from the train split, for vector-index experiments: the same
300 questions, the dev paragraphs first, then train paragraphs in a fixed
shuffled order. Every size is a prefix of the next ("nested tiers"), so a
smaller corpus is a slice of a bigger one and its vectors can be reused.

Doc ids are a hash of the Wikipedia title: titles contain spaces, and saved
rankings use the whitespace-separated TREC format.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Iterable

from lab.common.datasets.beir import BeirData
from lab.common.types import Doc

HF_NAME = "hotpotqa/hotpot_qa"


@dataclass
class HotpotQAData(BeirData):
    answers: dict[str, str] = field(default_factory=dict)  # qid -> gold answer
    types: dict[str, str] = field(default_factory=dict)    # qid -> "bridge" | "comparison"


def doc_id(title: str) -> str:
    return "hp_" + hashlib.sha1(title.encode()).hexdigest()[:12]


def build(rows: Iterable[dict[str, Any]], name: str) -> HotpotQAData:
    """Turn raw HotpotQA records into corpus, queries, labels, answers, types."""
    corpus: dict[str, Doc] = {}
    data = HotpotQAData(name, [], {}, {})
    for r in rows:
        qid = str(r["id"])
        for title, sentences in zip(r["context"]["title"], r["context"]["sentences"]):
            did = doc_id(title)
            if did not in corpus:  # the same Wikipedia paragraph serves several questions
                corpus[did] = Doc(did, title, "".join(sentences).strip())
        gold = {doc_id(t) for t in r["supporting_facts"]["title"]}
        data.queries[qid] = r["question"]
        data.labels[qid] = {d: 1 for d in sorted(gold)}
        data.answers[qid] = r["answer"]
        data.types[qid] = r["type"]
    data.corpus = list(corpus.values())
    return data


def restrict(data: HotpotQAData, qids: Iterable[str]) -> HotpotQAData:
    """Keep the whole corpus but only these questions (and their labels, answers, types)."""
    keep = set(qids)
    pick = lambda d: {q: v for q, v in d.items() if q in keep}  # noqa: E731
    out = HotpotQAData(data.name, data.corpus, pick(data.queries), pick(data.labels))
    out.answers, out.types = pick(data.answers), pick(data.types)
    return out


def _sample(n: int, seed: int):
    from datasets import load_dataset

    ds = load_dataset(HF_NAME, "distractor", split="validation")
    return ds, sorted(random.Random(seed).sample(range(len(ds)), n))


def load_hotpotqa_mini(n: int = 300, seed: int = 0, name: str = "hotpotqa-mini") -> HotpotQAData:
    ds, idx = _sample(n, seed)
    return build((ds[i] for i in idx), name)


def load_hotpotqa_pooled(n: int = 300, seed: int = 0, name: str = "hotpotqa-pooled") -> HotpotQAData:
    """The same n questions as the mini corpus, searched over every dev paragraph (~66k)."""
    ds, idx = _sample(n, seed)
    return restrict(build(ds, name), (str(ds[i]["id"]) for i in idx))


def nested_corpus(dev: HotpotQAData, extra: Iterable[Doc], n_docs: int | None, seed: int = 0) -> list[Doc]:
    """The dev corpus, then extra paragraphs not already in it, in a seeded
    shuffle, cut at n_docs (None = all). Every size is a prefix of the next."""
    have = {d.doc_id for d in dev.corpus}
    rest: dict[str, Doc] = {}
    for d in extra:
        if d.doc_id not in have and d.doc_id not in rest:
            rest[d.doc_id] = d
    order = sorted(rest)  # dict order depends on the source; sort first so the shuffle is stable
    random.Random(seed).shuffle(order)
    corpus = dev.corpus + [rest[i] for i in order]
    if n_docs is not None and n_docs < len(dev.corpus):
        raise ValueError(f"n_docs={n_docs} is below the {len(dev.corpus)} dev paragraphs")
    return corpus[:n_docs] if n_docs is not None else corpus


def load_hotpotqa_scaled(n_docs: int | None, n: int = 300, seed: int = 0,
                         name: str = "hotpotqa-all") -> HotpotQAData:
    """The pooled questions over a bigger corpus: every dev paragraph plus train
    paragraphs up to n_docs in total (None = every train paragraph, about 0.5M)."""
    from datasets import load_dataset

    pooled = load_hotpotqa_pooled(n=n, seed=seed, name=name)
    train = build(load_dataset(HF_NAME, "distractor", split="train"), "train")
    pooled.corpus = nested_corpus(pooled, train.corpus, n_docs, seed)
    return pooled
