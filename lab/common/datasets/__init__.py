from lab.common.datasets.beir import BeirData, load_beir
import re

from lab.common.datasets.hotpotqa import (HotpotQAData, load_hotpotqa_mini, load_hotpotqa_pooled,
                                          load_hotpotqa_scaled)

__all__ = ["BeirData", "HotpotQAData", "load_beir", "load_data", "load_hotpotqa_mini",
           "load_hotpotqa_pooled", "load_hotpotqa_scaled"]

# Dataset names that are not BEIR names. Everything else goes to load_beir.
_LOADERS = {
    "hotpotqa-mini": lambda: load_hotpotqa_mini(n=300, seed=0),
    # Same 300 questions, corpus = paragraphs of all 7,405 dev questions (~66k).
    "hotpotqa-pooled": lambda: load_hotpotqa_pooled(n=300, seed=0),
    # Same 300 questions, dev + every train paragraph (about 0.5M), for index experiments.
    "hotpotqa-all": lambda: load_hotpotqa_scaled(None, n=300, seed=0),
}
# hotpotqa-<N>k: the same, cut at N thousand paragraphs (e.g. hotpotqa-200k).
_SCALED = re.compile(r"hotpotqa-(\d+)k")


def load_data(name: str) -> BeirData:
    """Load any dataset by the name a config uses ("scifact", "hotpotqa-mini")."""
    loader = _LOADERS.get(name)
    if loader:
        return loader()
    if m := _SCALED.fullmatch(name):
        return load_hotpotqa_scaled(int(m.group(1)) * 1000, n=300, seed=0, name=name)
    return load_beir(name)
