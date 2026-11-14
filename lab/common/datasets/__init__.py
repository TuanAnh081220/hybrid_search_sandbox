from lab.common.datasets.beir import BeirData, load_beir
from lab.common.datasets.hotpotqa import HotpotQAData, load_hotpotqa_mini, load_hotpotqa_pooled

__all__ = ["BeirData", "HotpotQAData", "load_beir", "load_data", "load_hotpotqa_mini",
           "load_hotpotqa_pooled"]

# Dataset names that are not BEIR names. Everything else goes to load_beir.
_LOADERS = {
    "hotpotqa-mini": lambda: load_hotpotqa_mini(n=300, seed=0),
    # Same 300 questions, corpus = paragraphs of all 7,405 dev questions (~66k).
    "hotpotqa-pooled": lambda: load_hotpotqa_pooled(n=300, seed=0),
}


def load_data(name: str) -> BeirData:
    """Load any dataset by the name a config uses ("scifact", "hotpotqa-mini")."""
    loader = _LOADERS.get(name)
    return loader() if loader else load_beir(name)
