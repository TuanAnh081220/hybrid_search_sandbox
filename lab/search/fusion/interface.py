from __future__ import annotations

from abc import ABC, abstractmethod

from lab.common.types import Hit


class Fuser(ABC):
    """Merges several ranked lists for the same query into one (RRF, convex).

    `lists` are in retriever order, each sorted best first; returns the top
    `k` of the merged list.
    """

    name: str = "fuser"

    @abstractmethod
    def fuse(self, lists: list[list[Hit]], k: int) -> list[Hit]: ...
