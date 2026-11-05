"""HotpotQA mini-corpus: two-step questions with answers, for phase 2.

BeIR/hotpotqa has the questions and labels but no answers, and a 5.2M
paragraph corpus. So we read the original release instead
(hotpotqa/hotpot_qa, "distractor" setting, dev split): every question comes
with its answer, a type (bridge or comparison), and 10 Wikipedia paragraphs,
2 of them "gold" (marked in `supporting_facts`) and 8 look-alike distractors.

We sample n questions with a fixed seed and pool their paragraphs into one
corpus (about 3k for 300 questions). Labels hold the 2 gold paragraphs, so
phase 1 search and scoring run on it unchanged.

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


def load_hotpotqa_mini(n: int = 300, seed: int = 0, name: str = "hotpotqa-mini") -> HotpotQAData:
    from datasets import load_dataset

    ds = load_dataset(HF_NAME, "distractor", split="validation")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    return build((ds[i] for i in idx), name)
